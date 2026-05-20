"""30_L55_drivers_thought.py — 复用 28 的逻辑,跑 thought_synth_html L55 驱动神经元

跟 28 对比看跨任务 L55 神经元一致性:#1889 在 thought 也强吗?
"""
import sys, json, torch
sys.stdout.reconfigure(encoding="utf-8")

PT_IN = r"J:/amr/neuron_transplant/outputs/chain_thought_synth_html.pt"
OUT_JSON = r"J:/amr/neuron_transplant/outputs/L55_drivers_thought_synth_html.json"
LAYER = 55
TOP_K = 30

# Reference: L55#1889 was top driver in code_lc_gemini
REF_NEURONS_FROM_CODE = [1889, 11000, 10521, 19058, 19661, 7482, 5923, 6588, 6585, 10008,
                          2240, 21467, 8484, 7163, 15961, 15556, 8563, 17221, 2211, 400]

print(f"[1] Load chain thought_synth_html...")
d = torch.load(PT_IN, map_location="cpu", weights_only=False)
A_mlp = d["path_A"]["mlp_intermediate"][LAYER].float()
B_mlp = d["path_B"]["mlp_intermediate"][LAYER].float()
L = min(A_mlp.shape[0], B_mlp.shape[0])
print(f"  L={LAYER}, A_seq={A_mlp.shape[0]}, B_seq={B_mlp.shape[0]}, compare={L}")
A_mlp = A_mlp[:L]; B_mlp = B_mlp[:L]

print(f"\n[2] thought-only L55 top drivers (diff_max):")
diff = (A_mlp - B_mlp).abs()
diff_max = diff.max(dim=0)
diff_mean = diff.mean(dim=0)
A_max = A_mlp.max(dim=0)
B_max = B_mlp.max(dim=0)

top_max = diff_max.values.topk(TOP_K)
print(f"  {'rk':>3s} {'neuron':>6s}  {'diff_max':>8s}  {'@pos':>5s}  {'A_val':>7s}  {'B_val':>7s}  {'A_max':>6s}  {'B_max':>6s}")
top_list = []
for r in range(TOP_K):
    ni = top_max.indices[r].item()
    dm = top_max.values[r].item()
    pos = diff_max.indices[ni].item()
    a_v = A_mlp[pos, ni].item()
    b_v = B_mlp[pos, ni].item()
    a_m = A_max.values[ni].item()
    b_m = B_max.values[ni].item()
    top_list.append({"rank": r+1, "neuron": ni, "diff_max": dm, "at_pos": pos,
                     "A_val": a_v, "B_val": b_v, "A_max": a_m, "B_max": b_m})
    print(f"  {r+1:>3d} {ni:>6d}  {dm:>8.3f}  {pos:>5d}  {a_v:>+7.2f}  {b_v:>+7.2f}  {a_m:>6.2f}  {b_m:>6.2f}")


print(f"\n[3] L55 reference neurons from code_lc_gemini — same neurons in thought?")
print(f"  {'neuron':>6s}  {'diff_max':>8s}  {'@pos':>5s}  {'A_max':>6s}  {'B_max':>6s}  {'diff_mean':>9s}  {'rank_in_thought':>15s}")
# Build neuron -> rank map (by diff_max)
rank_map = {top_max.indices[r].item(): r+1 for r in range(diff_max.values.shape[0])}
for ni in REF_NEURONS_FROM_CODE:
    dm = diff_max.values[ni].item()
    pos = diff_max.indices[ni].item()
    a_m = A_max.values[ni].item()
    b_m = B_max.values[ni].item()
    dme = diff_mean[ni].item()
    # rank by diff_max
    all_sorted_max = diff_max.values.sort(descending=True)
    rank_here = (all_sorted_max.indices == ni).nonzero().item() + 1 if (all_sorted_max.indices == ni).any() else -1
    print(f"  {ni:>6d}  {dm:>8.3f}  {pos:>5d}  {a_m:>6.2f}  {b_m:>6.2f}  {dme:>9.3f}  {rank_here:>15d}")


with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({"layer": LAYER, "top_K": TOP_K, "L": L,
               "top_by_diff_max": top_list,
               "ref_from_code": REF_NEURONS_FROM_CODE}, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")
