"""14b_static_qa_diff_clean.py — 静态 QA 差分(带 token mask)

跟 14 区别: freq_diff 只在 "有语义" 的 token 上累积,过滤掉:
  - 长度 ≤ 1 (单字符)
  - 纯标点 / 纯空白
  - special token (<X>)
  - 数字单字符 (0-9)
  - 单字母大小写 (A-Z, a-z 单字符)

期望: target_dir 更纯粹反映"代码语义风格差异",top 神经元不再是"通用碎屑写入器"
"""
import os, sys, json, struct, sqlite3, time
sys.stdout.reconfigure(encoding="utf-8")
import torch
from collections import defaultdict, Counter
from transformers import AutoTokenizer

QA_PATH   = r"J:\amr\amr_wtf\data\gemma_TargetedDrugs\gemma_code_GB01.json"
DB_31B    = r"J:\amr\neuron_typology\31b\outputs\all_neurons_31b.db"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
OUT_JSON  = r"J:\amr\neuron_transplant\outputs\static_qa_diff_clean.json"
DEVICE = "cuda:0"
LAYERS = list(range(10, 51))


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


print("[1] Tokenizer...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)

# ─── token classify: which ids are "semantic" ─────────────
print(f"\n[2] Pre-classify 262144 tokens for semantic mask...", flush=True)
PUNCT = set(" \t\n\r.,;:!?_-`'\"()[]{}<>|/*+=#$%&^~@\\")
def is_semantic(s):
    """True if token has semantic content (length>=2, not pure punct/space, not special, not single digit/letter)"""
    s_stripped = s.strip()
    if len(s_stripped) <= 1: return False
    if all(c in PUNCT for c in s_stripped): return False
    if s.startswith('<') and s.endswith('>'): return False
    # 排除 token start with '<unused'
    if s.startswith('<unused'): return False
    # 单字母 (a-z, A-Z, 单数字)
    if len(s_stripped) == 1 and s_stripped.isalnum(): return False
    return True

semantic_mask = torch.zeros(262144, dtype=torch.bool)
n_semantic = 0
for tid in range(262144):
    s = tok.decode([tid], skip_special_tokens=False)
    if is_semantic(s):
        semantic_mask[tid] = True
        n_semantic += 1
print(f"    semantic tokens: {n_semantic} / 262144 ({n_semantic/262144*100:.1f}%)")


# ─── Load QA pair ──────────────────────────────────────────
print(f"\n[3] Load QA + compute clean freq_diff...", flush=True)
with open(QA_PATH, "r", encoding="utf-8") as f:
    qa = json.load(f)
A_text = qa["A"][0]["cot"] + "\n" + qa["A"][0]["response"]
B_text = qa["B"][0]["cot"] + "\n" + qa["B"][0]["response"]

A_ids = tok.encode(A_text, add_special_tokens=False)
B_ids = tok.encode(B_text, add_special_tokens=False)
freq_A = Counter(A_ids)
freq_B = Counter(B_ids)

# 只保留 semantic tokens
freq_A_clean = Counter({t: c for t, c in freq_A.items() if semantic_mask[t]})
freq_B_clean = Counter({t: c for t, c in freq_B.items() if semantic_mask[t]})
total_A = sum(freq_A_clean.values())
total_B = sum(freq_B_clean.values())
print(f"    A clean tokens: {total_A} / {len(A_ids)}")
print(f"    B clean tokens: {total_B} / {len(B_ids)}")

diff_freq = {}
for t in set(freq_A_clean) | set(freq_B_clean):
    diff_freq[t] = freq_B_clean.get(t, 0) / total_B - freq_A_clean.get(t, 0) / total_A

sorted_diff = sorted(diff_freq.items(), key=lambda x: -x[1])
print(f"\n  Top 25 B-favored semantic tokens:")
for tid, v in sorted_diff[:25]:
    print(f"    {tok.decode([tid])!r:30s}  freq_diff = {v:+.5f}  (A:{freq_A_clean.get(tid,0)}, B:{freq_B_clean.get(tid,0)})")
print(f"\n  Top 25 A-favored semantic tokens:")
for tid, v in sorted_diff[-25:]:
    print(f"    {tok.decode([tid])!r:30s}  freq_diff = {v:+.5f}  (A:{freq_A_clean.get(tid,0)}, B:{freq_B_clean.get(tid,0)})")


# ─── target direction ──────────────────────────────────────
print(f"\n[4] Load 31B embed, build target direction...", flush=True)
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
V_31b, H_31b = embed_31b.shape

diff_vec = torch.zeros(V_31b, device=DEVICE)
for tid, v in diff_freq.items():
    if tid < V_31b:
        diff_vec[tid] = v

target_dir = embed_31b.t() @ diff_vec
print(f"    target_dir ||.|| = {target_dir.norm():.5f}")
# Normalize for cosine-style comparison
target_dir_normed = target_dir / target_dir.norm().clamp_min(1e-9)


# ─── Load functional neurons ───────────────────────────────
print(f"\n[5] Load 31B functional neurons...", flush=True)
conn = sqlite3.connect(DB_31B); cur = conn.cursor()
cur.execute(f"""
    SELECT layer, neuron, v32_class, focus_gate, focus_down, align, down_norm
    FROM neurons
    WHERE v32_class IN ('functional_xl_strong', 'functional_token_focused')
      AND layer BETWEEN {LAYERS[0]} AND {LAYERS[-1]}
    ORDER BY layer, neuron
""")
rows = cur.fetchall()
candidates = [{"idx": i, "layer": r[0], "neuron": r[1], "v32": r[2],
               "fg": r[3], "fd": r[4], "al": r[5], "dn": r[6]} for i, r in enumerate(rows)]
N = len(candidates)
print(f"    {N} candidates")
by_layer = defaultdict(list)
for c in candidates:
    by_layer[c["layer"]].append((c["idx"], c["neuron"]))


# ─── compute diff_score (use cosine-normalized) ─────────────
print(f"\n[6] Streaming compute cosine diff_score...", flush=True)
diff_scores = torch.zeros(N)
t0 = time.time()
for L in sorted(by_layer.keys()):
    items = by_layer[L]
    func_idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    d_cols = W_down.index_select(1, func_idx).T.contiguous()
    d_normed = d_cols / d_cols.norm(dim=1, keepdim=True).clamp_min(1e-9)
    scores = d_normed @ target_dir_normed
    for k, (fp_idx, _) in enumerate(items):
        diff_scores[fp_idx] = scores[k].cpu()
    del W_down, d_cols
    torch.cuda.empty_cache()
print(f"    elapsed {time.time()-t0:.1f}s")
print(f"    diff_score (cosine) range: [{diff_scores.min():.3f}, {diff_scores.max():.3f}]")


# ─── Cuneiform filter ──────────────────────────────────────
print(f"\n[7] Compute cuneiform_cos filter (in 31B)...", flush=True)
cun_ids = [tid for tid in range(V_31b) if any(0x12000 <= ord(c) <= 0x123FF for c in tok.decode([tid], skip_special_tokens=False))]
cun_ids_t = torch.tensor(cun_ids, device=DEVICE)
cun_axis = embed_31b[cun_ids_t].mean(0)
cun_axis = cun_axis / cun_axis.norm()
cuneiform_cos = torch.zeros(N)
for L in sorted(by_layer.keys()):
    items = by_layer[L]
    func_idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    d_cols = W_down.index_select(1, func_idx).T.contiguous()
    d_normed = d_cols / d_cols.norm(dim=1, keepdim=True).clamp_min(1e-9)
    cos = (d_normed @ cun_axis).abs()
    for k, (fp_idx, _) in enumerate(items):
        cuneiform_cos[fp_idx] = cos[k].cpu()
    del W_down, d_cols
    torch.cuda.empty_cache()


# ─── Filter & rank ──────────────────────────────────────────
mask_clean = cuneiform_cos < 0.3
diff_scores_filtered = diff_scores.clone()
diff_scores_filtered[~mask_clean] = -2.0

top_B = diff_scores_filtered.argsort(descending=True)[:50].tolist()

print(f"\n  N total: {N}, clean (cun_cos<0.3): {int(mask_clean.sum())}")
layer_dist = Counter(candidates[i]["layer"] for i in top_B)
print(f"  Top-50 B-favored layer dist: {dict(sorted(layer_dist.items()))}")


# ─── Dump top 20 specs ──────────────────────────────────────
print(f"\n[8] Top 20 B-favored neurons specs:", flush=True)
embed_31b_T = embed_31b.T.contiguous()
top_records = []
for r, i in enumerate(top_B[:20]):
    c = candidates[i]
    g_row = raw_read_31b(f"model.language_model.layers.{c['layer']}.mlp.gate_proj.weight").to(DEVICE).float()[c["neuron"]]
    d_col = raw_read_31b(f"model.language_model.layers.{c['layer']}.mlp.down_proj.weight").to(DEVICE).float()[:, c["neuron"]]
    g_logits = g_row @ embed_31b_T
    d_logits = d_col @ embed_31b_T
    _, g_top = g_logits.topk(10)
    _, d_top = d_logits.topk(10)
    g_strs = [tok.decode([t.item()]) for t in g_top]
    d_strs = [tok.decode([t.item()]) for t in d_top]
    print(f"\n  #{r+1}  L{c['layer']}#{c['neuron']}  diff={diff_scores[i].item():+.4f}  cun_cos={cuneiform_cos[i].item():.3f}  [{c['v32']}]")
    print(f"     GATE: {' | '.join(repr(s) for s in g_strs)}")
    print(f"     DOWN: {' | '.join(repr(s) for s in d_strs)}")
    top_records.append({
        "rank": r+1, "layer": c["layer"], "neuron": c["neuron"], "v32": c["v32"],
        "diff_score": diff_scores[i].item(),
        "cuneiform_cos": cuneiform_cos[i].item(),
        "gate_top": g_strs, "down_top": d_strs,
    })
    del g_row, d_col
    torch.cuda.empty_cache()


# Save
all_recs = []
for r, i in enumerate(top_B):
    c = candidates[i]
    all_recs.append({
        "rank": r+1, "layer": c["layer"], "neuron": c["neuron"], "v32": c["v32"],
        "diff_score": diff_scores[i].item(),
        "cuneiform_cos": cuneiform_cos[i].item(),
    })

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "method": "static QA diff with semantic-token mask",
        "QA_source": "gemma_code_GB01.json",
        "n_semantic_tokens": n_semantic,
        "target_dir_norm": target_dir.norm().item(),
        "diff_score_range": [diff_scores.min().item(), diff_scores.max().item()],
        "top50_B_favored_layer_dist": dict(layer_dist),
        "top20_specs": top_records,
        "top50_records": all_recs,
        "top_B_tokens": [{"tok": tok.decode([tid]), "freq_diff": v} for tid, v in sorted_diff[:30]],
        "top_A_tokens": [{"tok": tok.decode([tid]), "freq_diff": v} for tid, v in sorted_diff[-30:]],
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")
conn.close()
print("[Done]")
