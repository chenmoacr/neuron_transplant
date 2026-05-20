"""10_analyze_culprits.py — 找乱码最大贡献神经元

5000 个 31B 神经元 → 每个的 down_target ∈ R^1536 (E2B 空间)
对每个: 投到 E2B vocab → top-15 → 统计污染指标:
    cuneiform 占比 (U+12000-U+123FF)
    unused_xxx token 占比 (Gemma 的 unused 预留 token)
    控制字符占比 (\\x00-\\x1F)
    ascii 边角 token 占比 (单字符 + 标点)
    罕用 unicode 占比 (>U+2E80)

每个神经元的 culprit_score = 上述指标加权和

输出: top-100 culprit 神经元 + 各层分布
"""
import os, sys, json, struct, sqlite3, time
sys.stdout.reconfigure(encoding="utf-8")
import torch
import torch.nn.functional as F
from collections import defaultdict, Counter

DB_31B    = r"J:\amr\neuron_typology\31b\outputs\all_neurons_31b.db"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
OUT_JSON  = r"J:\amr\neuron_transplant\outputs\culprits.json"
DEVICE = "cuda:0"
LAYERS = list(range(20, 27))
N_TOTAL = 5000
K = 15  # top-K tokens per neuron 看 down


DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
with open(os.path.join(MODEL_31B, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
    weight_map_31b = json.load(f)["weight_map"]
shard_cache = {}
def raw_read_31b(key):
    sn = weight_map_31b[key]
    if sn not in shard_cache:
        p = os.path.join(MODEL_31B, sn)
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8")); hdr.pop("__metadata__", None)
        shard_cache[sn] = (hdr, hlen, p)
    hdr, hlen, p = shard_cache[sn]; m = hdr[key]
    s = 8 + hlen + m["data_offsets"][0]
    sz = m["data_offsets"][1] - m["data_offsets"][0]
    with open(p, "rb") as f:
        f.seek(s); raw = f.read(sz)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[m["dtype"]]).reshape(m["shape"])

E2B_SAFETENSORS = os.path.join(MODEL_E2B, "model.safetensors")
with open(E2B_SAFETENSORS, "rb") as f:
    hlen_e2b = struct.unpack("<Q", f.read(8))[0]
    hdr_e2b = json.loads(f.read(hlen_e2b).decode("utf-8")); hdr_e2b.pop("__metadata__", None)
def raw_read_e2b(key):
    m = hdr_e2b[key]
    s = 8 + hlen_e2b + m["data_offsets"][0]
    sz = m["data_offsets"][1] - m["data_offsets"][0]
    with open(E2B_SAFETENSORS, "rb") as f:
        f.seek(s); raw = f.read(sz)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[m["dtype"]]).reshape(m["shape"])


print("[1] Load embeds + tokenizer...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b_T = embed_31b.T.contiguous()
embed_e2b_T = embed_e2b.T.contiguous()
H_e = embed_e2b.shape[1]
print(f"    E2B {tuple(embed_e2b.shape)}, 31B {tuple(embed_31b.shape)}")

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)


# ─── Load candidates (same as 09) ────────────────────────────
print(f"\n[2] Load {N_TOTAL} candidates...", flush=True)
conn = sqlite3.connect(DB_31B); cur = conn.cursor()
cur.execute(f"""
    SELECT layer, neuron, v32_class, focus_gate, focus_down, align, down_norm
    FROM neurons
    WHERE v32_class IN ('functional_xl_strong', 'functional_token_focused')
      AND layer BETWEEN {LAYERS[0]} AND {LAYERS[-1]}
    ORDER BY (down_norm * focus_down) DESC
    LIMIT {N_TOTAL}
""")
rows = cur.fetchall()
candidates = [{"idx": i, "layer": r[0], "neuron": r[1], "v32": r[2],
               "fg": r[3], "fd": r[4], "al": r[5], "dn": r[6]} for i, r in enumerate(rows)]
conn.close()
by_layer = defaultdict(list)
for c in candidates:
    by_layer[c["layer"]].append((c["idx"], c["neuron"]))


# ─── Token classification function ────────────────────────────
print(f"\n[3] Pre-classify all 262144 tokens (for fast lookup)...", flush=True)
VOCAB = embed_e2b.shape[0]
# 用 tokenizer decode 来分类
token_class = torch.zeros(VOCAB, dtype=torch.int8)
# 0: clean text
# 1: cuneiform (U+12000-U+123FF)
# 2: unused (<unused...>)
# 3: control char (\x00-\x1F)
# 4: rare unicode (其他 supplementary 块)
# 5: garbage signal (specific known noise tokens like cameraContinuous, 感謝石頭, etc.)

GARBAGE_TOKENS = {
    " автоматлары", "감謝石頭", " ولوبیږئ", "cameraContinuous", " setPenis",
    "segmentsBar", " وړاندوین", " راجسټ", " فونبی", "ToGoResult",
    "SRPInterfaceItem", "ReturnType", "ParaPkg", "ConcurrentTask",
    " 사용하는", "AppDelegate", "sscType", "calcS", "Photosths",
    " दीदी", "দীননাথ", "শরনার্থিদের", " कॉनकॉर्ड", "<unused",
    "RoleId", "FormField", "BEDATUM", "GALADHRIM",
}

for tid in range(VOCAB):
    s = tok.decode([tid], skip_special_tokens=False)
    # 1. cuneiform
    if any(0x12000 <= ord(c) <= 0x123FF for c in s):
        token_class[tid] = 1
        continue
    # 2. unused token (<unused1234> etc)
    if s.startswith("<unused"):
        token_class[tid] = 2
        continue
    # 3. control char
    if any(ord(c) < 0x20 and c not in '\n\t' for c in s):
        token_class[tid] = 3
        continue
    # 5. known garbage
    if any(g in s for g in GARBAGE_TOKENS):
        token_class[tid] = 5
        continue
    # 4. rare unicode supplementary
    if any(ord(c) >= 0x10000 and not (0x1F300 <= ord(c) <= 0x1F9FF) for c in s):
        token_class[tid] = 4
        continue
    # else: 0 clean
print(f"    classified.   cuneiform={int((token_class==1).sum())}  unused={int((token_class==2).sum())}  control={int((token_class==3).sum())}  rare={int((token_class==4).sum())}  garbage={int((token_class==5).sum())}")


# ─── Stream extract + compute per-neuron culprit score ──────────
print(f"\n[4] Stream extract + compute culprit per neuron...", flush=True)
# culprit_score[i] = 在 down_target_i 投到 E2B vocab top-K 里, 污染 token 的占比
culprit_scores = torch.zeros(N_TOTAL)
top_tokens_per_neuron = [None] * N_TOTAL   # 存 top-15 token 的 id 列表

t0 = time.time()
for L in sorted(by_layer.keys()):
    items = by_layer[L]
    func_idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    d_cols = W_down.index_select(1, func_idx).T.contiguous()   # [n_layer, H_31b]
    n_layer = d_cols.shape[0]

    CHUNK = 256
    for s in range(0, n_layer, CHUNK):
        e = min(s + CHUNK, n_layer)
        # 1. 31B vocab top-K (same as 09)
        d_logits_31b = d_cols[s:e] @ embed_31b_T              # [chunk, V]
        _, d_ids_31b = d_logits_31b.topk(30, dim=1)
        # 2. E2B mean (same as 09)
        d_target = embed_e2b[d_ids_31b].mean(1)                # [chunk, H_e]
        # 3. project this target to E2B vocab top-K
        d_logits_e2b = d_target @ embed_e2b_T                  # [chunk, V]
        _, top_ids_e2b = d_logits_e2b.topk(K, dim=1)           # [chunk, K]

        for k in range(e - s):
            fp_idx = items[s + k][0]
            ids = top_ids_e2b[k].cpu().tolist()
            classes = token_class[top_ids_e2b[k].cpu()]
            # culprit_score = 污染 token 占比 (class != 0)
            n_polluted = int((classes != 0).sum())
            culprit_scores[fp_idx] = n_polluted / K
            top_tokens_per_neuron[fp_idx] = ids
        del d_logits_31b, d_logits_e2b, d_target

    del W_down, d_cols
    torch.cuda.empty_cache()
    elapsed = time.time() - t0
    print(f"    L{L:>2}  {n_layer:>5d} neurons  elapsed={elapsed:.1f}s")


# ─── Sort and report ────────────────────────────────────────────
print(f"\n[5] Sort and report...", flush=True)
sorted_idx = culprit_scores.argsort(descending=True)
top100 = sorted_idx[:100].tolist()
bottom100 = sorted_idx[-100:].tolist()

# 按层分布
layer_dist_top100 = Counter()
for i in top100:
    layer_dist_top100[candidates[i]["layer"]] += 1

# 平均 culprit score 各层
layer_avg = defaultdict(list)
for i, c in enumerate(candidates):
    layer_avg[c["layer"]].append(culprit_scores[i].item())
layer_avg_score = {L: sum(v)/len(v) for L, v in layer_avg.items()}

# v32 class 分布 top100
v32_dist_top100 = Counter(candidates[i]["v32"] for i in top100)

print(f"\n  Culprit score distribution:")
print(f"    n_neurons total: {N_TOTAL}")
print(f"    polluted (score >= 0.5): {int((culprit_scores >= 0.5).sum())}")
print(f"    polluted (score >= 0.3): {int((culprit_scores >= 0.3).sum())}")
print(f"    clean    (score <  0.1): {int((culprit_scores < 0.1).sum())}")
print(f"    mean: {culprit_scores.mean():.3f},  median: {culprit_scores.median():.3f}")

print(f"\n  Layer distribution in top-100 culprits:")
for L in sorted(LAYERS):
    print(f"    L{L}: {layer_dist_top100.get(L, 0):>3d}  (avg score = {layer_avg_score.get(L, 0):.3f})")

print(f"\n  v32 class in top-100: {dict(v32_dist_top100)}")

print(f"\n  Top 30 worst culprits:")
print(f"  {'rk':>3s}  {'31B id':>10s}  {'score':>6s}  {'class':>26s}  {'top-10 down tokens':50s}")
top_records = []
for r, i in enumerate(top100[:30]):
    c = candidates[i]
    toks = top_tokens_per_neuron[i][:10]
    tok_strs = [tok.decode([t]) for t in toks]
    classes = [int(token_class[t].item()) for t in toks]
    cls_names = {0:'.', 1:'C', 2:'U', 3:'X', 4:'R', 5:'G'}
    annotated = [f"{repr(s)}[{cls_names[cl]}]" for s, cl in zip(tok_strs, classes)]
    desc = " ".join(annotated[:5])
    print(f"  {r+1:>3d}  L{c['layer']}#{c['neuron']:<5d}  {culprit_scores[i].item():.3f}  {c['v32']:>26s}  {desc[:90]}")
    top_records.append({
        "rank": r+1, "layer": c["layer"], "neuron": c["neuron"],
        "v32": c["v32"], "score": culprit_scores[i].item(),
        "down_top10": tok_strs, "down_top10_classes": classes,
    })

# Save
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "N_total": N_TOTAL,
        "K": K,
        "stats": {
            "mean_score": culprit_scores.mean().item(),
            "median_score": culprit_scores.median().item(),
            "n_polluted_ge_05": int((culprit_scores >= 0.5).sum()),
            "n_polluted_ge_03": int((culprit_scores >= 0.3).sum()),
            "n_clean_lt_01": int((culprit_scores < 0.1).sum()),
        },
        "layer_distribution_top100": dict(layer_dist_top100),
        "layer_avg_score": layer_avg_score,
        "v32_class_top100": dict(v32_dist_top100),
        "top30_culprits": top_records,
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")
print("[Done]")
