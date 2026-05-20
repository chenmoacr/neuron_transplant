"""21_analyze_gb01_diff_both_signs.py — 从已有 31B GB01 差分 .pt 提取正负双向神经元

输入: outputs/qa_diff_31b_GB01.pt
      ↳ {score_in_A: [60,21504], score_in_B: [60,21504], diff_score: [60,21504],
         top_B_neurons, top_A_neurons, A_windows, B_windows, A_seq_len, B_seq_len}

输出: outputs/gb01_diff_both_signs.json
      - meta + 阈值
      - B_active (diff>0, B 亮 A 暗 = "正确代码激活"): top 100 + 全层分布
      - A_active (diff<0, A 亮 B 暗 = "错答案激活"): top 100 + 全层分布
      - 神经元唯一定位: (layer, neuron) + score_A + score_B + diff + |diff|/avg ratio
      - 按层分布直方图

注: score 是 |activation|.mean(window),非 signed mean,所以 "亮" 指激活幅度。
"""
import sys, json, torch
sys.stdout.reconfigure(encoding="utf-8")

PT_IN   = r"J:/amr/neuron_transplant/outputs/qa_diff_31b_GB01.pt"
JSON_OUT = r"J:/amr/neuron_transplant/outputs/gb01_diff_both_signs.json"
TOP_K   = 100   # 每方向取 top 100
LAYER_LO = 10   # server_15 跳过 L0-L9


print("[1] Load diff .pt...")
d = torch.load(PT_IN, map_location="cpu", weights_only=False)
sA = d["score_in_A"]   # [60, 21504]
sB = d["score_in_B"]
diff = d["diff_score"]
n_layers, inter = sA.shape
print(f"    shape: {n_layers} layers x {inter} neurons")
print(f"    A_seq_len={d['A_seq_len']}, B_seq_len={d['B_seq_len']}")
print(f"    A_windows: {len(d['A_windows'])}, B_windows: {len(d['B_windows'])}")


# ─── Sanity check ────────────────────────────────────────
print(f"\n[2] Global stats:")
print(f"    score_in_A: mean={sA.mean():.4f}, max={sA.max():.4f}")
print(f"    score_in_B: mean={sB.mean():.4f}, max={sB.max():.4f}")
print(f"    diff:       mean={diff.mean():+.4f}, max={diff.max():+.4f}, min={diff.min():+.4f}")

# Active mask (L >= LAYER_LO 才是有效的;L < LAYER_LO 全是 0,跳过)
valid_mask = torch.zeros_like(diff, dtype=torch.bool)
valid_mask[LAYER_LO:] = True
diff_masked = diff.clone()
diff_masked[~valid_mask] = 0.0


# ─── B-active top K (diff > 0) ──────────────────────────
print(f"\n[3] B-active (diff > 0, B 亮 A 暗) top {TOP_K}:")
flat = diff_masked.flatten()
top_pos = flat.topk(TOP_K)
B_active = []
print(f"    {'rk':>3s} {'L#neuron':>11s}  {'score_A':>7s}  {'score_B':>7s}  {'diff':>7s}  {'ratio':>6s}")
for r in range(TOP_K):
    idx = top_pos.indices[r].item()
    L, ni = idx // inter, idx % inter
    a, b = sA[L,ni].item(), sB[L,ni].item()
    df = b - a
    ratio = b / (a + 1e-6)
    rec = {"rank": r+1, "layer": int(L), "neuron": int(ni),
           "score_A": a, "score_B": b, "diff": df, "ratio_BA": ratio}
    B_active.append(rec)
    if r < 30:
        print(f"    {r+1:>3d} L{L:>2}#{ni:<5d}   {a:>7.3f}  {b:>7.3f}  {df:>+7.3f}  {ratio:>6.2f}")


# ─── A-active top K (diff < 0) ──────────────────────────
print(f"\n[4] A-active (diff < 0, A 亮 B 暗 = 错代码激活) top {TOP_K}:")
top_neg = flat.topk(TOP_K, largest=False)
A_active = []
print(f"    {'rk':>3s} {'L#neuron':>11s}  {'score_A':>7s}  {'score_B':>7s}  {'diff':>7s}  {'ratio':>6s}")
for r in range(TOP_K):
    idx = top_neg.indices[r].item()
    L, ni = idx // inter, idx % inter
    a, b = sA[L,ni].item(), sB[L,ni].item()
    df = b - a
    ratio = a / (b + 1e-6)
    rec = {"rank": r+1, "layer": int(L), "neuron": int(ni),
           "score_A": a, "score_B": b, "diff": df, "ratio_AB": ratio}
    A_active.append(rec)
    if r < 30:
        print(f"    {r+1:>3d} L{L:>2}#{ni:<5d}   {a:>7.3f}  {b:>7.3f}  {df:>+7.3f}  {ratio:>6.2f}")


# ─── Layer distribution ────────────────────────────────
def layer_hist(recs):
    h = {}
    for r in recs:
        h[r["layer"]] = h.get(r["layer"], 0) + 1
    return dict(sorted(h.items()))

B_layer_hist = layer_hist(B_active)
A_layer_hist = layer_hist(A_active)
print(f"\n[5] Layer distribution:")
print(f"    B-active top{TOP_K} per layer: {B_layer_hist}")
print(f"    A-active top{TOP_K} per layer: {A_layer_hist}")


# ─── Overlap with anchor-based top 50 (sanity) ─────────
existing_top_B = set((x[0], x[1]) for x in d["top_B_neurons"][:50])
existing_top_A = set((x[0], x[1]) for x in d["top_A_neurons"][:50])
recomputed_top_B = set((r["layer"], r["neuron"]) for r in B_active[:50])
recomputed_top_A = set((r["layer"], r["neuron"]) for r in A_active[:50])
print(f"\n[6] Recompute sanity vs existing top_50:")
print(f"    B-active recomputed ∩ existing: {len(recomputed_top_B & existing_top_B)}/50")
print(f"    A-active recomputed ∩ existing: {len(recomputed_top_A & existing_top_A)}/50")


# ─── Save ──────────────────────────────────────────────
out = {
    "meta": {
        "source": "qa_diff_31b_GB01.pt",
        "method": "score = |MLP intermediate|.mean(anchor window); diff = score_in_B - score_in_A",
        "n_layers_total": n_layers,
        "layer_lo": LAYER_LO,
        "intermediate_per_layer": inter,
        "A_seq_len": int(d["A_seq_len"]),
        "B_seq_len": int(d["B_seq_len"]),
        "A_n_windows": len(d["A_windows"]),
        "B_n_windows": len(d["B_windows"]),
        "top_k_each_direction": TOP_K,
    },
    "global_stats": {
        "diff_mean": float(diff.mean()), "diff_max": float(diff.max()),
        "diff_min": float(diff.min()),
        "score_A_max": float(sA.max()), "score_B_max": float(sB.max()),
    },
    "B_active_top": B_active,
    "A_active_top": A_active,
    "B_layer_hist": B_layer_hist,
    "A_layer_hist": A_layer_hist,
    "interpretation": {
        "B_active": "B 亮 A 暗 → 当模型生成 *正确代码* 时这些神经元被点亮。移植到 E2B 时用 *正 alpha* enhance,目标:让 E2B 在 code 任务上更接近 31B 的正确路径。",
        "A_active": "A 亮 B 暗 → 当模型生成 *错代码* 时这些神经元被点亮。移植时可以 (a) 用 *负 alpha* 做抑制器,(b) 或当作 contrastive 控制组,(c) 谨慎:有些可能是无害的'错代码场景下也会出现的通用激活'而非真正错误源。",
    },
}
with open(JSON_OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {JSON_OUT}")
print("[Done]")
