"""14_static_qa_diff.py — 静态 QA 差分(基于权重, 不需要 forward)

输入: gemma_code_GB01.json (LeetCode 233 A错 vs B对)
机制:
  1. A_text = A.cot + A.response (错答案的完整 cot + 输出)
     B_text = B.cot + B.response (对答案)
  2. tokenize 拿 token frequency,算 freq_B - freq_A 的差分向量 (vocab 维)
  3. 转到 31B hidden 空间: target_direction_31b = embed_31b.T @ diff_freq_vec
     (这个方向 = "向 B 的 token 写入" 的 hidden direction in 31B)
  4. 对每个 31B 神经元 c (L10-L50, functional):
       diff_score_c = down_col_c · target_direction_31b
                    > 0 → 偏好 B token 写入
                    < 0 → 偏好 A token 写入
  5. 同时叠加之前的 culprit_score 过滤 (去掉楔形/unused 污染源)
  6. 再叠加"多语言疑问词"过滤(top transferable 里看到的 'Why/なぜ/क्यों' 簇)
  7. 输出 top 50 by diff_score, 同时 dump gate/down top tokens

输出:
  outputs/static_qa_diff.json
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
OUT_JSON  = r"J:\amr\neuron_transplant\outputs\static_qa_diff.json"
DEVICE = "cuda:0"
LAYERS = list(range(10, 51))


# ─── safetensors raw read ──────────────────────────────────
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


print("[1] Load tokenizer (shared E2B/31B)...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)


# ─── Load QA pair ──────────────────────────────────────────
print(f"\n[2] Load QA pair from {os.path.basename(QA_PATH)}...", flush=True)
with open(QA_PATH, "r", encoding="utf-8") as f:
    qa = json.load(f)
A_item = qa["A"][0]
B_item = qa["B"][0]
A_text = A_item["cot"] + "\n" + A_item["response"]
B_text = B_item["cot"] + "\n" + B_item["response"]
print(f"    A text length: {len(A_text)} chars")
print(f"    B text length: {len(B_text)} chars")

A_ids = tok.encode(A_text, add_special_tokens=False)
B_ids = tok.encode(B_text, add_special_tokens=False)
print(f"    A tokens: {len(A_ids)},  B tokens: {len(B_ids)}")

freq_A = Counter(A_ids)
freq_B = Counter(B_ids)
all_ids = set(freq_A) | set(freq_B)
# 归一化频率 (每个段内除以总数, 然后做 diff)
total_A = sum(freq_A.values())
total_B = sum(freq_B.values())
diff_freq = {}
for t in all_ids:
    rf_a = freq_A.get(t, 0) / total_A
    rf_b = freq_B.get(t, 0) / total_B
    diff_freq[t] = rf_b - rf_a   # > 0 → B 段更多 token, < 0 → A 段更多

# top B-favored / A-favored tokens (for inspection)
sorted_diff = sorted(diff_freq.items(), key=lambda x: -x[1])
print(f"\n  Top 20 B-favored tokens (B 段独有):")
for tid, v in sorted_diff[:20]:
    print(f"    {tok.decode([tid])!r:30s}  freq_diff = {v:+.5f}  (A:{freq_A.get(tid,0)}, B:{freq_B.get(tid,0)})")
print(f"\n  Top 20 A-favored tokens (A 段独有, 错答案特征):")
for tid, v in sorted_diff[-20:]:
    print(f"    {tok.decode([tid])!r:30s}  freq_diff = {v:+.5f}  (A:{freq_A.get(tid,0)}, B:{freq_B.get(tid,0)})")


# ─── Construct target direction in 31B hidden space ────────
print(f"\n[3] Load 31B embed and construct target direction...", flush=True)
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
V_31b, H_31b = embed_31b.shape
print(f"    31B embed: {(V_31b, H_31b)}")

# diff_freq_vec ∈ R^V
diff_vec = torch.zeros(V_31b, device=DEVICE)
for tid, v in diff_freq.items():
    if tid < V_31b:
        diff_vec[tid] = v

# target_direction_31b = embed_31b.T @ diff_vec
# 这是个 R^5376 向量, 代表 "在 31B hidden space 里, '从 A 风格移向 B 风格' 的方向"
target_dir = embed_31b.t() @ diff_vec   # [H_31b]
target_dir_normed = target_dir / target_dir.norm()
print(f"    target direction ||.|| = {target_dir.norm():.3f}")
print(f"    normalized; in 31B hidden space")


# ─── Load 31B functional neurons ───────────────────────────
print(f"\n[4] Load 31B functional neurons (L{LAYERS[0]}-L{LAYERS[-1]})...", flush=True)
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
print(f"    total functional candidates: {N}")
by_layer = defaultdict(list)
for c in candidates:
    by_layer[c["layer"]].append((c["idx"], c["neuron"]))


# ─── Streaming: compute diff_score per neuron ──────────────
print(f"\n[5] Streaming compute diff_score = down_col · target_dir for {N} neurons...", flush=True)
diff_scores = torch.zeros(N)

t0 = time.time()
for L in sorted(by_layer.keys()):
    items = by_layer[L]
    func_idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    d_cols = W_down.index_select(1, func_idx).T.contiguous()    # [n_layer, H_31b]

    # diff_score = d_col · target_dir (raw dot product, retains magnitude)
    scores = d_cols @ target_dir_normed                          # [n_layer]
    for k, (fp_idx, _) in enumerate(items):
        diff_scores[fp_idx] = scores[k].cpu()

    del W_down, d_cols
    torch.cuda.empty_cache()
    elapsed = time.time() - t0
    print(f"    L{L:>2}  {len(items):>5d} neurons  elapsed={elapsed:.1f}s")


# ─── Load culprit scores (overlay filter) ──────────────────
print(f"\n[6] Load culprit_score (cuneiform pollution filter)...", flush=True)
# 之前 culprit 只算了 L20-L26 的 5000 个. 这次范围更大(L10-L50, ~105K), 重算一遍
# 但本脚本目的就是 diff_score, culprit_score 作过滤可以另外快速算
# 用 anti_hidden score 作 culprit 代理 (transferable_top1000 里就用过)

print(f"    fast culprit proxy: use cuneiform axis cos in 31B embed space")
# cuneiform ids in 31B vocab
cun_ids = []
for tid in range(min(V_31b, 262144)):
    s = tok.decode([tid], skip_special_tokens=False)
    if any(0x12000 <= ord(c) <= 0x123FF for c in s):
        cun_ids.append(tid)
cun_ids_t = torch.tensor(cun_ids, device=DEVICE)
cun_axis_31b = embed_31b[cun_ids_t].mean(0)
cun_axis_31b = cun_axis_31b / cun_axis_31b.norm()
print(f"    cuneiform axis (31B) ready, {len(cun_ids)} tokens")

# 各神经元跟 cuneiform axis 的 |cos|
cuneiform_cos = torch.zeros(N)
t0 = time.time()
for L in sorted(by_layer.keys()):
    items = by_layer[L]
    func_idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    d_cols = W_down.index_select(1, func_idx).T.contiguous()
    d_normed = d_cols / d_cols.norm(dim=1, keepdim=True).clamp_min(1e-9)
    cos = (d_normed @ cun_axis_31b).abs()
    for k, (fp_idx, _) in enumerate(items):
        cuneiform_cos[fp_idx] = cos[k].cpu()
    del W_down, d_cols
    torch.cuda.empty_cache()
print(f"    elapsed {time.time()-t0:.1f}s")


# ─── Combine: top by diff_score, filter by cuneiform_cos < 0.3 ─
print(f"\n[7] Filter and rank...", flush=True)
mask_clean = cuneiform_cos < 0.3      # 不在 cuneiform 子空间
diff_scores_filtered = diff_scores.clone()
diff_scores_filtered[~mask_clean] = -1e9  # 排除掉污染源

# Top by B-favored
top_B = diff_scores_filtered.argsort(descending=True)[:100].tolist()
# Top by A-favored (反向 score 高)
top_A = diff_scores_filtered.argsort(descending=False)
# 但要排除被 mask 掉的, 取 cuneiform_cos < 0.3 的最小 diff_score
top_A_valid = [int(i) for i in top_A.tolist() if mask_clean[i]][:50]

print(f"    total functional: {N}")
print(f"    clean (cuneiform_cos<0.3): {int(mask_clean.sum())}")
print(f"    diff_score range: [{diff_scores.min():.3f}, {diff_scores.max():.3f}]")

# 按层分布(top 100 B-favored)
layer_dist = Counter(candidates[i]["layer"] for i in top_B)
print(f"\n  Top-100 B-favored layer distribution:")
for L in sorted(layer_dist.keys()):
    print(f"    L{L}: {layer_dist[L]}")


# ─── Dump top 30 B-favored neurons' specs ──────────────────
print(f"\n[8] Dump top 30 B-favored neurons (with 31B vocab gate/down top tokens)...", flush=True)
embed_31b_T = embed_31b.T.contiguous()
top_records = []
print(f"  {'rk':>3s}  {'L':>3s}  {'#':>5s}  {'diff':>6s}  {'cun_cos':>7s}  {'class':>26s}  gate/down top-8")
for r, i in enumerate(top_B[:30]):
    c = candidates[i]
    # Read gate row + down col
    g_row = raw_read_31b(f"model.language_model.layers.{c['layer']}.mlp.gate_proj.weight").to(DEVICE).float()[c["neuron"]]
    d_col = raw_read_31b(f"model.language_model.layers.{c['layer']}.mlp.down_proj.weight").to(DEVICE).float()[:, c["neuron"]]
    g_logits = g_row @ embed_31b_T
    d_logits = d_col @ embed_31b_T
    _, g_top = g_logits.topk(8)
    _, d_top = d_logits.topk(8)
    g_strs = [tok.decode([t.item()]) for t in g_top]
    d_strs = [tok.decode([t.item()]) for t in d_top]
    print(f"  {r+1:>3d}  L{c['layer']:>2}  {c['neuron']:>5d}  {diff_scores[i].item():>+6.3f}  {cuneiform_cos[i].item():>7.3f}  {c['v32']:>26s}")
    print(f"        GATE: {' | '.join(repr(s) for s in g_strs)}")
    print(f"        DOWN: {' | '.join(repr(s) for s in d_strs)}")
    top_records.append({
        "rank": r+1, "layer": c["layer"], "neuron": c["neuron"], "v32": c["v32"],
        "diff_score": diff_scores[i].item(),
        "cuneiform_cos": cuneiform_cos[i].item(),
        "gate_top": g_strs, "down_top": d_strs,
    })
    del g_row, d_col
    torch.cuda.empty_cache()


# ─── Save ──────────────────────────────────────────────────
all_top_records = []
for r, i in enumerate(top_B[:100]):
    c = candidates[i]
    all_top_records.append({
        "rank": r+1, "layer": c["layer"], "neuron": c["neuron"], "v32": c["v32"],
        "diff_score": diff_scores[i].item(),
        "cuneiform_cos": cuneiform_cos[i].item(),
    })

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "QA_source": "gemma_code_GB01.json",
        "layers_used": LAYERS,
        "n_functional_candidates": N,
        "n_clean_after_cuneiform_filter": int(mask_clean.sum()),
        "target_direction_norm": target_dir.norm().item(),
        "diff_score_range": [diff_scores.min().item(), diff_scores.max().item()],
        "top100_B_favored_layer_dist": dict(layer_dist),
        "top30_B_favored_with_specs": top_records,
        "top100_B_favored": all_top_records,
        "top_B_favored_tokens": [{"tok": tok.decode([tid]), "freq_diff": v} for tid, v in sorted_diff[:30]],
        "top_A_favored_tokens": [{"tok": tok.decode([tid]), "freq_diff": v} for tid, v in sorted_diff[-30:]],
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")
conn.close()
print("[Done]")
