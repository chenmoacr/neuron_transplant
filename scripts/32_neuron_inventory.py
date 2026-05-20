"""32_neuron_inventory.py — 盘点所有 31B 候选神经元来源 + 去重统计"""
import os, sys, json
sys.stdout.reconfigure(encoding="utf-8")

OUT = r"J:\amr\neuron_transplant\outputs"

# 加载各个来源
sources = {}

# 1. GB01 anchor-based QA diff
d = json.load(open(os.path.join(OUT, "qa_diff_31b_GB01.json"), encoding="utf-8"))
sources["GB01_anchor_B_active"]  = [(n["layer"], n["neuron"]) for n in d["top_B_neurons"]]
sources["GB01_anchor_A_active"]  = [(n["layer"], n["neuron"]) for n in d["top_A_neurons"]]

# 2. GB01 双向 100 (L>=10)
d2 = json.load(open(os.path.join(OUT, "gb01_diff_both_signs.json"), encoding="utf-8"))
sources["GB01_dual_B_top100"] = [(n["layer"], n["neuron"]) for n in d2["B_active_top"]]
sources["GB01_dual_A_top100"] = [(n["layer"], n["neuron"]) for n in d2["A_active_top"]]

# 3. C 池 L41-L57
c = json.load(open(os.path.join(OUT, "c_pool_L41-L57.json"), encoding="utf-8"))
sources["C_pool_L41-L57"] = [(n["layer"], n["neuron"]) for n in c]

# 4. 8-QA path B-A diff
m = json.load(open(os.path.join(OUT, "qa_diff_8_full.json"), encoding="utf-8"))
sources["8QA_cross_consistent_B"]   = [(n["layer"], n["neuron"]) for n in m["cross_qa_consistent_B"]]
sources["8QA_lit_functional"]       = [(n["layer"], n["neuron"]) for n in m["lit_functional_top"]]
sources["8QA_code_functional"]      = [(n["layer"], n["neuron"]) for n in m["code_functional_top"]]
sources["8QA_thought_functional"]   = [(n["layer"], n["neuron"]) for n in m["thought_functional_top"]]
sources["C_prime_pool_105"]         = [(n["layer"], n["neuron"]) for n in m["transplant_candidate_pool"]]

# 5. multi-QA analysis (10 QA单边激活,cross-task相对比较)
mq = json.load(open(os.path.join(OUT, "multi_qa_analysis.json"), encoding="utf-8"))
sources["multiQA_code_specific"]       = [(n["layer"], n["neuron"]) for n in mq["code_specific_top50"]]
sources["multiQA_lit_specific"]        = [(n["layer"], n["neuron"]) for n in mq["literature_specific_top50"]]
sources["multiQA_GB01_fullseq_B"]      = [(n["layer"], n["neuron"]) for n in mq["gb01_full_seq_top50_B_unique"]]
sources["multiQA_GB01_ctrl_handpick"]  = [(n["layer"], n["neuron"]) for n in mq["GB01_ctrl_cross_validate"]]

# 6. chain L55 drivers
l1 = json.load(open(os.path.join(OUT, "L55_drivers_code_lc_gemini.json"), encoding="utf-8"))
sources["chain_L55_drivers_code"] = [(55, n["neuron"]) for n in l1["union_unique_neurons"]]

# thought L55 drivers (top 30 hard-coded from log since JSON didn't save due to script 30 bug)
sources["chain_L55_drivers_thought"] = [(55, ni) for ni in [
    1889, 11000, 20948, 5546, 10008, 19661, 19058, 11673, 3258, 17221,
    4457, 2240, 6094, 6585, 7191, 17555, 16539, 5866, 10521, 8563,
    400, 16529, 16846, 16384, 10594, 14915, 7936, 14164, 15266, 16061
]]

# 7. L55#1889 单点
sources["chain_L55_1889_deep"] = [(55, 1889)]


# ─── 报告 ────────────────────────────────────────────────
print(f"{'='*80}\n  31B 候选神经元盘点(各来源)\n{'='*80}")
print(f"\n{'来源':<35s} {'数量':>6s}")
for name, lst in sources.items():
    print(f"  {name:<35s} {len(lst):>6d}")

# 去重统计
all_unique = set()
for lst in sources.values():
    all_unique.update(lst)
print(f"\n  ALL UNIQUE (跨所有来源去重): {len(all_unique)}")


# 按类型分组(根据方法学语义)
print(f"\n{'='*80}\n  按方法学类型聚合\n{'='*80}")

GROUPS = {
    "A. 真 QA 差分 (B>A, 候选 ENHANCE 移植)": [
        "GB01_anchor_B_active",
        "GB01_dual_B_top100",
        "8QA_cross_consistent_B",
        "8QA_code_functional",
        "8QA_lit_functional",
        "8QA_thought_functional",
        "C_prime_pool_105",
    ],
    "B. 任务专属 (cross-task ratio)": [
        "multiQA_code_specific",
        "multiQA_lit_specific",
    ],
    "C. 反向: A>B (错代码 / 懒模式) - 不直接移植": [
        "GB01_anchor_A_active",
        "GB01_dual_A_top100",
    ],
    "D. 手挑可解释 (if/else 神经元)": [
        "multiQA_GB01_ctrl_handpick",
    ],
    "E. chain 数据 per-token 驱动神经元(L55)": [
        "chain_L55_drivers_code",
        "chain_L55_drivers_thought",
        "chain_L55_1889_deep",
    ],
    "F. 层位 filter": [
        "C_pool_L41-L57",
    ],
    "G. 其他口径": [
        "multiQA_GB01_fullseq_B",
    ],
}

for group_name, src_names in GROUPS.items():
    group_unique = set()
    for n in src_names:
        if n in sources:
            group_unique.update(sources[n])
    contrib = ", ".join(src_names)
    print(f"\n  {group_name}")
    print(f"    源: {contrib}")
    print(f"    去重总数: {len(group_unique)}")


# 按层分布(跨所有来源)
print(f"\n{'='*80}\n  按层分布(所有来源去重后)\n{'='*80}")
layer_hist = {}
for L, ni in all_unique:
    layer_hist[L] = layer_hist.get(L, 0) + 1
total = sum(layer_hist.values())
print(f"\n  Layer  Count  %")
sorted_layers = sorted(layer_hist.items())
for L, c in sorted_layers:
    pct = 100 * c / total
    bar = "█" * int(pct * 1.5)
    print(f"  L{L:>2}   {c:>4d}  ({pct:>5.1f}%) {bar}")


# 高频候选 (出现在多个来源)
print(f"\n{'='*80}\n  跨多来源高频候选 (出现>=3 个来源)\n{'='*80}")
from collections import Counter
membership = Counter()
for src_name, lst in sources.items():
    for ln in set(lst):
        membership[ln] += 1
high_freq = [(ln, c) for ln, c in membership.items() if c >= 3]
high_freq.sort(key=lambda x: -x[1])
print(f"\n  {len(high_freq)} 个神经元跨 >=3 来源")
print(f"  {'rk':>3s}  {'L#neuron':>11s}  {'in_N_sources':>13s}  appears_in")
for r, (ln, c) in enumerate(high_freq[:30]):
    L, ni = ln
    in_srcs = [s for s, lst in sources.items() if ln in lst]
    print(f"  {r+1:>3d}  L{L:>2}#{ni:<5d}    {c:>13d}  {', '.join(in_srcs[:3]) + (' ...' if len(in_srcs)>3 else '')}")
