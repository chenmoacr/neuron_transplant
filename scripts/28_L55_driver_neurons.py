"""28_L55_driver_neurons.py — 在 code_lc_gemini 的 L55 上,找驱动 A/B 分歧最大的神经元

L55 是 divergence 分析最大分歧层 (dist 1.15)。找在该层哪些神经元的 A vs B 激活差异最大。

输入: outputs/chain_code_lc_gemini.pt
输出: outputs/L55_drivers_code_lc_gemini.json

分析每个神经元 (21504 个):
  1. activation_diff_max:max over pos |A[t, n] - B[t, n]|  → 任意位置激活差最大值
  2. activation_diff_mean: mean over pos |A[t, n] - B[t, n]|
  3. A_strong_pos / B_strong_pos: A/B 各自最大激活位置

对前 30 给出详细数据。
"""
import sys, json, torch
sys.stdout.reconfigure(encoding="utf-8")

PT_IN = r"J:/amr/neuron_transplant/outputs/chain_code_lc_gemini.pt"
OUT_JSON = r"J:/amr/neuron_transplant/outputs/L55_drivers_code_lc_gemini.json"
LAYER = 55
TOP_K = 30

print(f"[1] Load chain code_lc_gemini...")
d = torch.load(PT_IN, map_location="cpu", weights_only=False)
A_mlp = d["path_A"]["mlp_intermediate"][LAYER].float()   # [635, 21504]
B_mlp = d["path_B"]["mlp_intermediate"][LAYER].float()   # [720, 21504]
L = min(A_mlp.shape[0], B_mlp.shape[0])
print(f"    L={LAYER}, A_seq={A_mlp.shape[0]}, B_seq={B_mlp.shape[0]}, comparing first {L} positions")
A_mlp = A_mlp[:L]
B_mlp = B_mlp[:L]

print(f"[2] Compute per-neuron divergence stats...")
diff = (A_mlp - B_mlp).abs()    # [L, 21504]
diff_max = diff.max(dim=0)      # values + indices
diff_mean = diff.mean(dim=0)
# also per-neuron, where A is loud vs B is loud
A_max = A_mlp.max(dim=0)
B_max = B_mlp.max(dim=0)

print(f"    diff_max  range: [{diff_max.values.min():.3f}, {diff_max.values.max():.3f}]")
print(f"    diff_mean range: [{diff_mean.min():.3f}, {diff_mean.max():.3f}]")

# Rank by diff_max
top_max = diff_max.values.topk(TOP_K)
# Rank by diff_mean
top_mean = diff_mean.topk(TOP_K)

print(f"\n[3] Top {TOP_K} by diff_max (单个位置激活差最大):")
print(f"  {'rk':>3s} {'neuron':>6s}  {'diff_max':>8s}  {'@pos':>5s}  {'A_val':>7s}  {'B_val':>7s}  {'A_max':>6s}  {'B_max':>6s}")
top_max_list = []
for r in range(TOP_K):
    ni = top_max.indices[r].item()
    dm = top_max.values[r].item()
    pos = diff_max.indices[ni].item()
    a_v = A_mlp[pos, ni].item()
    b_v = B_mlp[pos, ni].item()
    a_m = A_max.values[ni].item()
    b_m = B_max.values[ni].item()
    rec = {"rank": r+1, "neuron": ni, "diff_max": dm, "at_pos": pos,
           "A_val": a_v, "B_val": b_v, "A_max": a_m, "B_max": b_m,
           "A_max_pos": A_max.indices[ni].item(), "B_max_pos": B_max.indices[ni].item(),
           "diff_mean": diff_mean[ni].item()}
    top_max_list.append(rec)
    print(f"  {r+1:>3d} {ni:>6d}  {dm:>8.3f}  {pos:>5d}  {a_v:>+7.2f}  {b_v:>+7.2f}  {a_m:>6.2f}  {b_m:>6.2f}")

print(f"\n[4] Top {TOP_K} by diff_mean (持续激活差):")
print(f"  {'rk':>3s} {'neuron':>6s}  {'diff_mean':>9s}  {'A_max':>6s}  {'B_max':>6s}  {'A>B?':>5s}")
top_mean_list = []
for r in range(TOP_K):
    ni = top_mean.indices[r].item()
    dm = top_mean.values[r].item()
    a_m = A_max.values[ni].item()
    b_m = B_max.values[ni].item()
    rec = {"rank": r+1, "neuron": ni, "diff_mean": dm,
           "A_max": a_m, "B_max": b_m, "diff_max": diff_max.values[ni].item()}
    top_mean_list.append(rec)
    direction = "A" if a_m > b_m else "B"
    print(f"  {r+1:>3d} {ni:>6d}  {dm:>9.3f}  {a_m:>6.2f}  {b_m:>6.2f}  {direction:>5s}")

# 求两个 top 列表的并集
union = {}
for r in top_max_list + top_mean_list:
    union[r["neuron"]] = r
union_list = sorted(union.values(), key=lambda r: max(r.get("diff_max",0), r.get("diff_mean",0)), reverse=True)
print(f"\n[5] Union of top_max ∪ top_mean: {len(union_list)} unique neurons")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({"layer": LAYER, "top_K": TOP_K, "seq_compared": L,
               "top_by_diff_max": top_max_list,
               "top_by_diff_mean": top_mean_list,
               "union_unique_neurons": union_list}, f, ensure_ascii=False, indent=2)
print(f"[saved] {OUT_JSON}")
