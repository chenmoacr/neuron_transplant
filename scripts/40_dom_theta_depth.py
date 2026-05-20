"""40_dom_theta_depth.py — Mass-Mean (DoM) probing on multi_qa_acts.pt

构造两个轴:
  θ_depth          = mean(5 lit QA mean-acts) − mean(2 code QA mean-acts)
  θ_thought_orth   = thought_synth_html mean-acts − mean(2 code QA mean-acts)

约定 multi_qa_acts.pt 里 mean[L,n] = mean(abs(intermediate)) over tokens —— 即 SwiGLU
intermediate 在所有 token 位置的平均绝对激活强度. 这本身不是 raw activation, 但作为
"该 neuron 是否在 lit-style 上活跃"的 proxy 仍然合理.

输出:
  outputs/theta_depth.pt: {theta_depth [60,21504], theta_thought [60,21504],
                            mu_lit, mu_code, mu_thought, mu_codeB}
  outputs/theta_depth_stats.json: per-layer 强度统计
"""
import os, sys, json
sys.stdout.reconfigure(encoding="utf-8")

import torch
from pathlib import Path

ROOT = Path(r"J:\amr")
ACTS_PATH = ROOT / "neuron_transplant" / "outputs" / "multi_qa_acts.pt"
OUT_PT   = ROOT / "neuron_transplant" / "outputs" / "theta_depth.pt"
OUT_JSON = ROOT / "neuron_transplant" / "outputs" / "theta_depth_stats.json"

LIT_KEYS  = ["lit01_lisa", "lit02_silence", "lit03_walnut", "lit04_prison", "lit05_intervene"]
CODE_KEYS = ["code_html_gemini", "code_lc_gemini"]   # 短代码生成
CODE_B    = "code_lc_gemma_B"   # B 路径 (gemma 自己写的对版本)
THOUGHT   = "thought_synth_html"

print(f"[load] {ACTS_PATH}", flush=True)
d = torch.load(ACTS_PATH, map_location="cpu", weights_only=False)
print(f"  keys: {list(d.keys())}", flush=True)

# 提 means
def stack(keys):
    return torch.stack([d[k]["means"] for k in keys], dim=0)  # [n_qa, 60, 21504]

mu_lit_all  = stack(LIT_KEYS)
mu_code_all = stack(CODE_KEYS)
mu_codeB    = d[CODE_B]["means"]      # [60, 21504]
mu_thought  = d[THOUGHT]["means"]     # [60, 21504]

mu_lit  = mu_lit_all.mean(dim=0)   # [60, 21504]
mu_code = mu_code_all.mean(dim=0)  # [60, 21504]

theta_depth   = mu_lit - mu_code
theta_thought = mu_thought - mu_code

# 也算 lit - codeB 作为一个对照轴 (B 是 gemma 自己, 跟 lit 都是"长 generate")
theta_depth_vs_codeB = mu_lit - mu_codeB

print(f"\n[shape] theta_depth = {tuple(theta_depth.shape)}", flush=True)

# Per-layer stats
stats = []
for L in range(60):
    td = theta_depth[L]
    tt = theta_thought[L]
    tdB = theta_depth_vs_codeB[L]
    # 双轴同号率
    same_sign = ((td * tt) > 0).float().mean().item()
    stats.append({
        "L": L,
        "td_mean": float(td.mean()),
        "td_std": float(td.std()),
        "td_abs_max": float(td.abs().max()),
        "td_p99": float(td.abs().quantile(0.99)),
        "td_top10_neurons": td.abs().topk(10).indices.tolist(),
        "td_top10_vals": [float(v) for v in td.abs().topk(10).values],
        "tt_mean": float(tt.mean()),
        "tt_abs_max": float(tt.abs().max()),
        "double_axis_same_sign_rate": round(same_sign, 4),
        "td_vs_codeB_corr": float(torch.corrcoef(torch.stack([td, tdB]))[0,1]),
    })

# Top signal layers (by |θ_depth|.p99)
sorted_by_signal = sorted(stats, key=lambda x: -x["td_p99"])
print("\n[top-15 layers by |θ_depth| p99]", flush=True)
for s in sorted_by_signal[:15]:
    print(f"  L{s['L']:>2}  p99={s['td_p99']:.3f}  abs_max={s['td_abs_max']:.3f}  "
          f"double_sign_rate={s['double_axis_same_sign_rate']:.3f}  "
          f"corr(td,tdB)={s['td_vs_codeB_corr']:.3f}", flush=True)

# Save
torch.save({
    "theta_depth": theta_depth,
    "theta_thought": theta_thought,
    "theta_depth_vs_codeB": theta_depth_vs_codeB,
    "mu_lit": mu_lit,
    "mu_code": mu_code,
    "mu_codeB": mu_codeB,
    "mu_thought": mu_thought,
}, OUT_PT)
print(f"\n[save] {OUT_PT}  ({OUT_PT.stat().st_size/1e6:.1f}MB)", flush=True)

json.dump({
    "method": "Mass-Mean (DoM) on multi_qa_acts.pt mean(abs) intermediate activations",
    "lit_keys": LIT_KEYS,
    "code_keys": CODE_KEYS,
    "thought_key": THOUGHT,
    "codeB_key": CODE_B,
    "per_layer_stats": stats,
}, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"[save] {OUT_JSON}", flush=True)
