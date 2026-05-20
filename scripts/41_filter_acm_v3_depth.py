"""41_filter_acm_v3_depth.py — 三重过滤生成 ACM_v3 depth 子池

过滤规则:
  (1) ∈ 105 池 (cprime_pool_105.json) — 已知 QA-diff 强信号
  (2) v32_class ∈ {functional_token_focused, knowledge_strong, knowledge_topic}
      — 避开 functional_xl_weak 杂质
  (3) θ_depth × θ_thought_orth 同号 — true depth (lit & thought 共享的"努力理解"),
      不是纯 lit-stylistic
  (4) |θ_depth| >= 该层 p75 (per-layer 自适应阈值, 不同层信号尺度差异大)

输出:
  acm_v3_depth_pool.json   — 子池清单 (含元数据)
  acm_v3_filter_report.txt — 过滤详情 + 淘汰原因
"""
import os, sys, json, sqlite3
sys.stdout.reconfigure(encoding="utf-8")

import torch
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(r"J:\amr")
POOL_PATH  = ROOT / "neuron_transplant" / "outputs" / "cprime_pool_105.json"
THETA_PATH = ROOT / "neuron_transplant" / "outputs" / "theta_depth.pt"
DB_PATH    = ROOT / "neuron_typology" / "31b" / "outputs" / "all_neurons_31b.db"
OUT_JSON   = ROOT / "neuron_transplant" / "outputs" / "acm_v3_depth_pool.json"
OUT_TXT    = ROOT / "neuron_transplant" / "outputs" / "acm_v3_filter_report.txt"

CLEAN_CLASSES = {"functional_token_focused", "knowledge_strong", "knowledge_topic"}

print("[load] pool + theta + db", flush=True)
pool = json.load(open(POOL_PATH, encoding="utf-8"))
theta_data = torch.load(THETA_PATH, map_location="cpu", weights_only=False)
theta_depth = theta_data["theta_depth"]     # [60, 21504]
theta_thought = theta_data["theta_thought"] # [60, 21504]

# v32_class 批量查
conn = sqlite3.connect(str(DB_PATH))
cur = conn.cursor()
need = [(s["layer"], s["neuron"]) for s in pool]
ph = ",".join("(?, ?)" for _ in need)
flat = [v for pair in need for v in pair]
cur.execute(
    f"SELECT layer, neuron, v32_class, complexity FROM neurons WHERE (layer, neuron) IN (VALUES {ph})",
    flat
)
v32_map = {(L, n): {"v32": v, "cx": cx} for L, n, v, cx in cur.fetchall()}

# 每层 p75 阈值 (per-layer adaptive)
per_layer_p75 = {}
for L in range(60):
    per_layer_p75[L] = float(theta_depth[L].abs().quantile(0.75))

print(f"\n[filter] applying 4 rules to 105 sources...", flush=True)

# 逐一筛选
results = []
filter_trace = []

for src in pool:
    L = src["layer"]
    n = src["neuron"]
    td = float(theta_depth[L, n])
    tt = float(theta_thought[L, n])
    v32_info = v32_map.get((L, n), {"v32": "?", "cx": None})
    v32 = v32_info["v32"]
    p75 = per_layer_p75[L]

    # 过滤逻辑
    reasons_kept = []
    reasons_dropped = []

    # 规则 1: 在 105 池里 (默认 OK, 因为我们就是从池里扫)
    # 规则 2: v32 干净
    if v32 in CLEAN_CLASSES:
        reasons_kept.append(f"v32={v32}")
    else:
        reasons_dropped.append(f"v32_dirty={v32}")

    # 规则 3: 双轴同正 (td > 0 AND tt > 0)
    # mean(abs(intermediate)) 是激活强度: + 表示 lit/thought 任务时激活更强
    # 同正 = 真 depth-prefer; 同负 = code-prefer (反例,不要)
    if td > 0 and tt > 0:
        reasons_kept.append(f"both_positive(lit+thought_prefer)")
    elif td < 0 and tt < 0:
        reasons_dropped.append(f"both_negative(code_prefer)")
    else:
        sign_descr = f"td{'+' if td > 0 else '-'}/tt{'+' if tt > 0 else '-'}"
        reasons_dropped.append(f"sign_mismatch={sign_descr}")

    # 规则 4: |td| >= p75
    if abs(td) >= p75 and abs(td) > 0.05:  # 全局 floor 0.05
        reasons_kept.append(f"td_strong={td:+.3f}(>=p75={p75:.3f})")
    else:
        reasons_dropped.append(f"td_weak={td:+.3f}(<p75={p75:.3f})")

    kept = len(reasons_dropped) == 0

    entry = {
        "rank": src["rank"], "layer": L, "neuron": n,
        "source_group": src["source_group"],
        "v32_class": v32,
        "complexity": v32_info["cx"],
        "theta_depth": round(td, 4),
        "theta_thought": round(tt, 4),
        "layer_p75": round(p75, 4),
        "kept": kept,
        "reasons_kept": reasons_kept,
        "reasons_dropped": reasons_dropped,
    }
    filter_trace.append(entry)
    if kept:
        results.append(entry)

# 按 |theta_depth| 排序保留集
results.sort(key=lambda x: -abs(x["theta_depth"]))

print(f"\n[result] kept {len(results)} / {len(pool)} sources", flush=True)
print(f"\n=== ACM_v3 depth subpool ({len(results)} neurons) ===", flush=True)
print(f"{'rank':<4} {'L#n':<12} {'v32_class':<28} {'θ_depth':<10} {'θ_thought':<10} {'group':<22}",
      flush=True)
for r in results:
    print(f"  {r['rank']:<4} L{r['layer']:>2}#{r['neuron']:<6} {r['v32_class']:<28} "
          f"{r['theta_depth']:+.3f}    {r['theta_thought']:+.3f}    {r['source_group']}",
          flush=True)

# 淘汰原因统计
drop_reasons = Counter()
for e in filter_trace:
    for r in e["reasons_dropped"]:
        # 简化 reason key (去掉数值)
        key = r.split("=")[0]
        drop_reasons[key] += 1
print(f"\n[drop reasons distribution]", flush=True)
for k, v in drop_reasons.most_common():
    print(f"  {k}: {v}")

# 保留集按 layer 分布
keep_layer_dist = Counter(r["layer"] for r in results)
print(f"\n[kept neurons by layer]", flush=True)
for L in sorted(keep_layer_dist):
    print(f"  L{L}: {keep_layer_dist[L]}", flush=True)

# 保留集按 v32 分布
keep_v32_dist = Counter(r["v32_class"] for r in results)
print(f"\n[kept neurons by v32]", flush=True)
for k, v in keep_v32_dist.most_common():
    print(f"  {k}: {v}")

# Save
json.dump({
    "meta": {
        "n_input_pool": len(pool),
        "n_kept": len(results),
        "filter_rules": [
            "∈ 105 池 (cprime_pool_105.json)",
            "v32_class ∈ {functional_token_focused, knowledge_strong, knowledge_topic}",
            "θ_depth × θ_thought_orth > 0 (true depth not pure stylistic)",
            "|θ_depth| >= layer-p75 且 > 0.05",
        ],
    },
    "subpool": results,
    "full_trace": filter_trace,
}, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n[save] {OUT_JSON}", flush=True)

# Save text report
with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write(f"# ACM_v3 depth subpool filtering report\n\n")
    f.write(f"输入: 105 池 (cprime_pool_105.json)\n")
    f.write(f"输出: {len(results)} neurons kept\n\n")
    f.write(f"## 过滤规则\n")
    f.write(f"1. ∈ 105 池\n")
    f.write(f"2. v32_class ∈ {sorted(CLEAN_CLASSES)}\n")
    f.write(f"3. θ_depth × θ_thought_orth > 0 (true depth)\n")
    f.write(f"4. |θ_depth| >= layer-p75 且 > 0.05\n\n")
    f.write(f"## Kept ({len(results)})\n\n")
    for r in results:
        f.write(f"  L{r['layer']:>2}#{r['neuron']:<6}  v32={r['v32_class']:<28} "
                f"θd={r['theta_depth']:+.4f} θt={r['theta_thought']:+.4f}  "
                f"src={r['source_group']}\n")
    f.write(f"\n## Dropped ({len(pool) - len(results)})\n\n")
    for e in filter_trace:
        if not e["kept"]:
            f.write(f"  L{e['layer']:>2}#{e['neuron']:<6}  drop: {', '.join(e['reasons_dropped'])}\n")
print(f"[save] {OUT_TXT}", flush=True)
