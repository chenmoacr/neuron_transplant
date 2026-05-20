"""12_transferable_filter.py — 在抽取阶段筛 transferable functional neurons

对 31B L10-L50 所有 functional_xl_strong + functional_token_focused 神经元算 5 个子分:
  score_clean       — DOWN top-15 (在 E2B vocab) 里 clean text 占比
  score_coherence   — DOWN top-15 的 E2B embed 内部 mean pairwise cos
                      (高 → 多语言同义聚簇; 注意排除 cuneiform 这种 trivial 高聚集)
  score_anti_hidden — 1 - |cos(d_target_e2b, cuneiform_axis_e2b)|
                      (远离 E2B 上 cuneiform 共有方向)
  score_orth_gate   — 1 - |cos(g_target_e2b, d_target_e2b)|
                      (gate ⊥ down → 真功能转换器)
  score_embed_norm  — mean(E2B embed row norm[top-15 ids]) / median(全 vocab norm)
                      (top-15 token 是不是 E2B 重用的方向)

综合 transferable_score = clean^1.5 × max(coherence,0) × anti_hidden × orth_gate × min(embed_norm,1)
  (clean 加重权, 因为它是最 hard constraint)

输出:
  outputs/transferable_per_layer.json   — 每层 score 分布 (mean/P50/P95/P99)
  outputs/transferable_top1000.json     — 全局 top-1000 神经元名单
"""
import os, sys, json, struct, sqlite3, time
sys.stdout.reconfigure(encoding="utf-8")
import torch
import torch.nn.functional as F
from collections import defaultdict

DB_31B    = r"J:\amr\neuron_typology\31b\outputs\all_neurons_31b.db"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
OUT_PER_LAYER = r"J:\amr\neuron_transplant\outputs\transferable_per_layer.json"
OUT_TOP1000   = r"J:\amr\neuron_transplant\outputs\transferable_top1000.json"
DEVICE = "cuda:0"
LAYERS = list(range(10, 51))  # L10-L50
K_31B = 30   # 31B vocab top-K (用来算 d_target_e2b)
K_E2B = 15   # E2B vocab top-K (用来算 5 个 score)


# ─── safetensors raw read helpers ────────────────────────────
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


# ─── Load embeds ────────────────────────────────────────────
print("[1] Load embeds + tokenizer...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_e2b_T = embed_e2b.T.contiguous()
embed_31b_T = embed_31b.T.contiguous()
H_e = embed_e2b.shape[1]
VOCAB = embed_e2b.shape[0]
print(f"    E2B {tuple(embed_e2b.shape)}, 31B {tuple(embed_31b.shape)}")

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)

# 全 vocab embed row norm (E2B), 用于 score_embed_norm 归一化
embed_e2b_norms = embed_e2b.norm(dim=1)   # [V]
norm_median = embed_e2b_norms.median().item()
print(f"    E2B embed norm median = {norm_median:.3f}")


# ─── Classify tokens (clean / cuneiform / unused / etc.) ────
print(f"\n[2] Classify {VOCAB} tokens...", flush=True)
GARBAGE_TOKENS = {
    " автоматлары", " ولوبیږئ", "cameraContinuous", " setPenis",
    "segmentsBar", " وړاندوین", " راجسټ", " فونبی", "ToGoResult",
    "SRPInterfaceItem", "ReturnType", "ParaPkg", "ConcurrentTask",
    "AppDelegate", "sscType", "calcS", "Photosths",
    "RoleId", "FormField", "BEDATUM", "GALADHRIM", "PhotoVideoButton",
    "testTakePhoto", "stepCharacter", "HistogramDetails", "nextLinkedList",
    "uitEnCPP", "SQLform", "AutoStabilise", "verificaAltura",
}
is_clean = torch.zeros(VOCAB, dtype=torch.bool)
is_cuneiform = torch.zeros(VOCAB, dtype=torch.bool)
for tid in range(VOCAB):
    s = tok.decode([tid], skip_special_tokens=False)
    has_cun = any(0x12000 <= ord(c) <= 0x123FF for c in s)
    is_cuneiform[tid] = has_cun
    if has_cun: continue
    if s.startswith("<unused"): continue
    if any(ord(c) < 0x20 and c not in '\n\t' for c in s): continue
    if any(g in s for g in GARBAGE_TOKENS): continue
    if any(ord(c) >= 0x10000 and not (0x1F300 <= ord(c) <= 0x1F9FF) for c in s): continue
    if s.strip() == "": continue
    is_clean[tid] = True
n_clean = int(is_clean.sum())
n_cun = int(is_cuneiform.sum())
print(f"    clean: {n_clean}, cuneiform: {n_cun}")

# cuneiform_axis_e2b: 706 个 cuneiform token 在 E2B embed 中的中心方向
cun_ids = is_cuneiform.nonzero(as_tuple=True)[0].to(DEVICE)
cun_axis_e2b = F.normalize(embed_e2b[cun_ids].mean(0), dim=0)   # [H_e]
print(f"    cuneiform axis e2b: ||.||={cun_axis_e2b.norm():.3f} (should be 1.0 after normalize)")


# ─── Load 31B functional neuron list ────────────────────────
print(f"\n[3] Load 31B functional neurons in L{LAYERS[0]}-L{LAYERS[-1]}...", flush=True)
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
print(f"    total functional candidates: {len(candidates)}")
by_layer = defaultdict(list)
for c in candidates:
    by_layer[c["layer"]].append((c["idx"], c["neuron"]))
N = len(candidates)


# ─── Streaming process ─────────────────────────────────────
print(f"\n[4] Streaming compute transferable_score for {N} neurons...", flush=True)
scores = {
    "clean":       torch.zeros(N),
    "coherence":   torch.zeros(N),
    "anti_hidden": torch.zeros(N),
    "orth_gate":   torch.zeros(N),
    "embed_norm":  torch.zeros(N),
    "total":       torch.zeros(N),
}

# E2B normalized embed (for coherence)
embed_e2b_normed = F.normalize(embed_e2b, dim=1)

t0 = time.time()
for L in sorted(by_layer.keys()):
    items = by_layer[L]
    func_idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    try:
        W_gate = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()
        W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    except Exception as e:
        print(f"    [skip L{L}] {e}")
        continue
    g_rows = W_gate.index_select(0, func_idx)
    d_cols = W_down.index_select(1, func_idx).T.contiguous()
    n_layer = g_rows.shape[0]

    CHUNK = 256
    for s in range(0, n_layer, CHUNK):
        e = min(s + CHUNK, n_layer)
        # 1. 投到 31B vocab, top-K (simple mean to E2B embed)
        g_logits_31b = g_rows[s:e] @ embed_31b_T              # [c, V]
        d_logits_31b = d_cols[s:e] @ embed_31b_T
        _, g_ids_31b = g_logits_31b.topk(K_31B, dim=1)
        _, d_ids_31b = d_logits_31b.topk(K_31B, dim=1)
        # mean to E2B embed
        g_target = embed_e2b[g_ids_31b].mean(1)               # [c, H_e]
        d_target = embed_e2b[d_ids_31b].mean(1)
        g_target_n = F.normalize(g_target, dim=1)
        d_target_n = F.normalize(d_target, dim=1)

        # 2. orth_gate
        cos_g_d = (g_target_n * d_target_n).sum(1)            # [c]
        s_orth = 1 - cos_g_d.abs()

        # 3. anti_hidden
        cos_d_cun = (d_target_n @ cun_axis_e2b)                # [c]
        s_anti = 1 - cos_d_cun.abs()

        # 4. E2B vocab top-K (for clean, coherence, embed_norm)
        d_logits_e2b = d_target @ embed_e2b_T                  # [c, V]
        _, top_ids_e2b = d_logits_e2b.topk(K_E2B, dim=1)       # [c, K]

        # 5. score_clean
        # clean mask lookup
        clean_mask = is_clean[top_ids_e2b.cpu()]               # [c, K]
        s_clean = clean_mask.float().mean(1).to(DEVICE)        # [c]

        # 6. score_coherence (mean pairwise cos in E2B embed normed)
        # top_ids_e2b: [c, K], embed_e2b_normed: [V, H_e]
        top_embs = embed_e2b_normed[top_ids_e2b]               # [c, K, H_e]
        # pairwise: top_embs @ top_embs.T per row → [c, K, K]
        sim_mat = torch.bmm(top_embs, top_embs.transpose(1, 2))  # [c, K, K]
        # mean of upper triangle (excluding diagonal)
        mask = torch.triu(torch.ones(K_E2B, K_E2B, device=DEVICE), diagonal=1).bool()
        s_coh = sim_mat[:, mask].mean(dim=1)                   # [c]

        # 7. score_embed_norm
        top_norms = embed_e2b_norms[top_ids_e2b]               # [c, K]
        s_norm = (top_norms.mean(1) / norm_median).clamp(0, 1)  # [c]

        # 8. total
        s_total = (s_clean.pow(1.5)
                   * s_coh.clamp(min=0)
                   * s_anti
                   * s_orth
                   * s_norm)

        # write back
        for k in range(e - s):
            fp_idx = items[s + k][0]
            scores["clean"][fp_idx]       = s_clean[k].cpu()
            scores["coherence"][fp_idx]   = s_coh[k].cpu()
            scores["anti_hidden"][fp_idx] = s_anti[k].cpu()
            scores["orth_gate"][fp_idx]   = s_orth[k].cpu()
            scores["embed_norm"][fp_idx]  = s_norm[k].cpu()
            scores["total"][fp_idx]       = s_total[k].cpu()

        del g_logits_31b, d_logits_31b, d_logits_e2b, g_target, d_target, sim_mat

    del W_gate, W_down, g_rows, d_cols
    torch.cuda.empty_cache()
    elapsed = time.time() - t0
    print(f"    L{L:>2}  {n_layer:>5d} neurons  elapsed={elapsed:.1f}s")


# ─── Per-layer statistics ──────────────────────────────────
print(f"\n[5] Per-layer transferable_score distribution...", flush=True)
per_layer_stats = {}
print(f"  {'L':>3s}  {'N':>5s}  {'mean':>7s}  {'P50':>7s}  {'P95':>7s}  {'P99':>7s}  {'P95_clean':>10s}")
for L in sorted(by_layer.keys()):
    indices = [x[0] for x in by_layer[L]]
    if not indices: continue
    tot = scores["total"][indices]
    cln = scores["clean"][indices]
    sorted_tot = tot.sort(descending=True).values
    n = len(indices)
    p50 = sorted_tot[n//2].item() if n > 0 else 0
    p95 = sorted_tot[max(0, n - n//20 - 1)].item() if n > 1 else 0
    p99 = sorted_tot[max(0, n - n//100 - 1)].item() if n > 1 else 0
    # clean P95
    sorted_cln = cln.sort(descending=True).values
    p95_clean = sorted_cln[max(0, n - n//20 - 1)].item() if n > 1 else 0
    per_layer_stats[L] = {
        "n": n,
        "mean_total": tot.mean().item(),
        "p50_total": p50, "p95_total": p95, "p99_total": p99,
        "p95_clean": p95_clean,
    }
    print(f"  L{L:>2}  {n:>5d}  {tot.mean():>7.4f}  {p50:>7.4f}  {p95:>7.4f}  {p99:>7.4f}  {p95_clean:>10.3f}")

with open(OUT_PER_LAYER, "w", encoding="utf-8") as f:
    json.dump({
        "config": {"layers": LAYERS, "K_31B": K_31B, "K_E2B": K_E2B},
        "per_layer": per_layer_stats,
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_PER_LAYER}")


# ─── Top-1000 ──────────────────────────────────────────────
print(f"\n[6] Top-1000 transferable neurons (global)...", flush=True)
sorted_idx = scores["total"].argsort(descending=True)
top_1000_idx = sorted_idx[:1000].tolist()

# Per-layer count in top-1000
top1000_layer_count = defaultdict(int)
for i in top_1000_idx:
    top1000_layer_count[candidates[i]["layer"]] += 1
print(f"\n  Top-1000 layer distribution:")
print(f"  {'L':>3s}  {'count':>6s}")
for L in sorted(top1000_layer_count.keys()):
    print(f"  L{L:>2}  {top1000_layer_count[L]:>6d}")

# Print top 30 with deep info
print(f"\n  Top 30 transferable neurons:")
print(f"  {'rk':>3s}  {'L':>3s}  {'#':>5s}  {'total':>6s}  {'cln':>5s}  {'coh':>5s}  {'ant':>5s}  {'ort':>5s}  {'nrm':>5s}  {'class':>26s}")
top_records = []
for r, i in enumerate(top_1000_idx[:30]):
    c = candidates[i]
    sc = {k: scores[k][i].item() for k in scores}
    print(f"  {r+1:>3d}  L{c['layer']:>2}  {c['neuron']:>5d}  {sc['total']:>6.4f}  "
          f"{sc['clean']:>5.3f}  {sc['coherence']:>5.3f}  {sc['anti_hidden']:>5.3f}  "
          f"{sc['orth_gate']:>5.3f}  {sc['embed_norm']:>5.3f}  {c['v32']:>26s}")
    top_records.append({
        "rank": r+1, "layer": c["layer"], "neuron": c["neuron"], "v32": c["v32"],
        "score_total": sc["total"], "score_clean": sc["clean"],
        "score_coherence": sc["coherence"], "score_anti_hidden": sc["anti_hidden"],
        "score_orth_gate": sc["orth_gate"], "score_embed_norm": sc["embed_norm"],
    })

# 全部 1000
all_records = []
for r, i in enumerate(top_1000_idx):
    c = candidates[i]
    sc = {k: scores[k][i].item() for k in scores}
    all_records.append({
        "rank": r+1, "layer": c["layer"], "neuron": c["neuron"], "v32": c["v32"],
        "score_total": sc["total"], "score_clean": sc["clean"],
        "score_coherence": sc["coherence"], "score_anti_hidden": sc["anti_hidden"],
        "score_orth_gate": sc["orth_gate"], "score_embed_norm": sc["embed_norm"],
    })

with open(OUT_TOP1000, "w", encoding="utf-8") as f:
    json.dump({
        "config": {"layers": LAYERS, "K_31B": K_31B, "K_E2B": K_E2B,
                   "formula": "clean^1.5 * max(coherence,0) * anti_hidden * orth_gate * min(embed_norm,1)"},
        "top1000_layer_distribution": dict(top1000_layer_count),
        "top1000": all_records,
        "top30_inspect": top_records,
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_TOP1000}")
conn.close()
print("[Done]")
