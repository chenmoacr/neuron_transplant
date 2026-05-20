"""45_figures.py — 文章配图生成

5 张核心图:
  fig1_v32_layer_distribution.png — 31B 60 层 v32_class 堆叠柱状图
  fig2_theta_depth_hourglass.png  — DoM θ_depth 60 层 p99 沙漏分布
  fig3_acm_v3_filter.png          — 105 池在 θ-θ 平面的散点 + ACM_v3 11 个高亮
  fig4_alpha_sweep.png            — α 稳定窗口
  fig5_5prompt_generalization.png — 5 prompt 泛化对比
"""
import os, sys, json, sqlite3
sys.stdout.reconfigure(encoding="utf-8")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(r"J:\amr")
OUT_DIR = ROOT / "neuron_transplant" / "outputs"
FIG_DIR = ROOT / "neuron_transplant" / "figures"
FIG_DIR.mkdir(exist_ok=True)


# ────────── Fig 1: v32 60 层分布堆叠柱 ──────────
print("Fig 1: v32 layer distribution")
conn = sqlite3.connect(str(ROOT / "neuron_typology" / "31b" / "outputs" / "all_neurons_31b.db"))
cur = conn.cursor()
classes = ["dead_real", "low_activity_uncertain", "functional_xl_weak",
           "functional_xl_strong", "functional_token_focused",
           "knowledge_topic", "knowledge_strong"]
data = {c: [0]*60 for c in classes}
for L in range(60):
    cur.execute("SELECT v32_class, COUNT(*) FROM neurons WHERE layer=? GROUP BY v32_class", (L,))
    for cls, n in cur.fetchall():
        if cls in data: data[cls][L] = n
conn.close()

fig, ax = plt.subplots(figsize=(13, 5.5))
layers = np.arange(60)
colors = {
    "dead_real":              "#cccccc",
    "low_activity_uncertain": "#999999",
    "functional_xl_weak":     "#90c0e0",
    "functional_xl_strong":   "#3080c0",
    "functional_token_focused":"#1050a0",
    "knowledge_topic":        "#f0a060",
    "knowledge_strong":       "#d04020",
}
labels_cn = {
    "dead_real": "dead",
    "low_activity_uncertain": "low activity",
    "functional_xl_weak":     "functional xl_weak",
    "functional_xl_strong":   "functional xl_strong",
    "functional_token_focused":"functional token_focused",
    "knowledge_topic":        "knowledge_topic",
    "knowledge_strong":       "knowledge_strong",
}
bottoms = np.zeros(60)
for cls in classes:
    vals = np.array(data[cls])
    ax.bar(layers, vals, bottom=bottoms, color=colors[cls], label=labels_cn[cls], width=0.85)
    bottoms += vals
ax.set_xlabel("Layer (L)")
ax.set_ylabel("neuron count")
ax.set_title("Gemma 4 31B 全 60 层 MLP 神经元 v32 分类分布(共 1,290,240 神经元)")
ax.set_xlim(-0.5, 59.5)
ax.legend(loc="upper center", ncol=4, fontsize=8, frameon=True)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_v32_layer_distribution.png", dpi=150)
plt.close()
print(f"  saved {FIG_DIR / 'fig1_v32_layer_distribution.png'}")


# ────────── Fig 2: θ_depth 沙漏 ──────────
print("Fig 2: theta_depth hourglass")
theta_pt = torch.load(OUT_DIR / "theta_depth.pt", map_location='cpu', weights_only=False)
theta_depth = theta_pt["theta_depth"]
theta_thought = theta_pt["theta_thought"]

p99_depth = theta_depth.abs().quantile(0.99, dim=1).numpy()
p99_thought = theta_thought.abs().quantile(0.99, dim=1).numpy()
double_sign = ((theta_depth * theta_thought) > 0).float().mean(dim=1).numpy()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
layers = np.arange(60)
ax1.bar(layers, p99_depth, color="#3080c0", alpha=0.85, label=r"$|\theta_{depth}|$ p99 (lit − code)")
ax1.bar(layers, p99_thought, color="#d04020", alpha=0.55, label=r"$|\theta_{thought}|$ p99 (thought − code)")
ax1.set_ylabel("p99 of |θ|")
ax1.set_title(r"DoM 双轴 $\theta_{depth}, \theta_{thought}$ 在 31B 60 层的强度分布")
ax1.legend(loc="upper left")
ax1.grid(axis='y', alpha=0.3)

# annotations on bands
ax1.axvspan(0, 18.5, color="#ffd0a0", alpha=0.25)
ax1.axvspan(18.5, 38.5, color="#a0a0a0", alpha=0.18)
ax1.axvspan(38.5, 59.5, color="#a0d0a0", alpha=0.25)
ax1.text(9, ax1.get_ylim()[1]*0.85, "L0-L18\n表面 vocab 差异(中文小说 vs 代码字符)",
         ha='center', va='top', fontsize=9, color="#604020")
ax1.text(28, ax1.get_ylim()[1]*0.85, "L19-L38\n塌陷区\n(xl_weak 主导)",
         ha='center', va='top', fontsize=9, color="#404040")
ax1.text(49, ax1.get_ylim()[1]*0.85, "L39-L59\n真信号区\n(knowledge + functional)",
         ha='center', va='top', fontsize=9, color="#205020")

ax2.bar(layers, double_sign, color="#606060", alpha=0.7)
ax2.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="50% 随机基线")
ax2.set_xlabel("Layer (L)")
ax2.set_ylabel("双轴同号率")
ax2.set_title("θ_depth 与 θ_thought 同号率(高 = 真 depth, 低 = 纯 lit-stylistic)")
ax2.set_xlim(-0.5, 59.5)
ax2.set_ylim(0, 1)
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_theta_depth_hourglass.png", dpi=150)
plt.close()
print(f"  saved {FIG_DIR / 'fig2_theta_depth_hourglass.png'}")


# ────────── Fig 3: 105 池散点 + ACM_v3 高亮 ──────────
print("Fig 3: ACM_v3 filter scatter")
pool = json.load(open(OUT_DIR / "cprime_pool_105.json", encoding="utf-8"))
acm_v3 = json.load(open(OUT_DIR / "acm_v3_depth_pool.json", encoding="utf-8"))["subpool"]
acm_v3_keys = {(r["layer"], r["neuron"]) for r in acm_v3}

# 查 v32_class
conn = sqlite3.connect(str(ROOT / "neuron_typology" / "31b" / "outputs" / "all_neurons_31b.db"))
cur = conn.cursor()
v32_map = {}
for src in pool:
    cur.execute("SELECT v32_class FROM neurons WHERE layer=? AND neuron=?",
                (src["layer"], src["neuron"]))
    r = cur.fetchone()
    if r: v32_map[(src["layer"], src["neuron"])] = r[0]
conn.close()

# 收集 θ
xs, ys, vs, in_acm = [], [], [], []
for src in pool:
    L, n = src["layer"], src["neuron"]
    td = float(theta_depth[L, n])
    tt = float(theta_thought[L, n])
    xs.append(td); ys.append(tt)
    vs.append(v32_map.get((L, n), "?"))
    in_acm.append((L, n) in acm_v3_keys)

xs = np.array(xs); ys = np.array(ys); in_acm = np.array(in_acm)
v32_colors = {
    "functional_xl_weak":      "#80b0d0",
    "functional_xl_strong":    "#3080c0",
    "functional_token_focused":"#1050a0",
    "low_activity_uncertain":  "#999999",
    "knowledge_topic":         "#f0a060",
    "knowledge_strong":        "#d04020",
}

fig, ax = plt.subplots(figsize=(10, 8))
# 背景四象限
ax.axhline(0, color='k', linewidth=0.5, alpha=0.6)
ax.axvline(0, color='k', linewidth=0.5, alpha=0.6)
ax.axhspan(0, max(ys)*1.1, xmin=0.5, xmax=1.0, color="#e0f0e0", alpha=0.4)
# 四象限文字
ax.text(0.97, 0.96, "lit + thought 同正\n(真 depth 区)", transform=ax.transAxes,
        ha='right', va='top', fontsize=10, color="#205020",
        bbox=dict(boxstyle="round", fc="white", alpha=0.7, ec="#90c090"))
ax.text(0.03, 0.04, "lit + thought 同负\n(code-prefer 区)", transform=ax.transAxes,
        ha='left', va='bottom', fontsize=10, color="#802020",
        bbox=dict(boxstyle="round", fc="white", alpha=0.7, ec="#c09090"))

for v32 in v32_colors:
    mask = np.array([v == v32 for v in vs]) & ~in_acm
    if mask.any():
        ax.scatter(xs[mask], ys[mask], c=v32_colors[v32], label=v32,
                   s=50, alpha=0.7, edgecolors='none')
    mask_in = np.array([v == v32 for v in vs]) & in_acm
    if mask_in.any():
        ax.scatter(xs[mask_in], ys[mask_in], c=v32_colors[v32],
                   s=180, alpha=1.0, edgecolors='black', linewidths=2,
                   marker='*', zorder=5)

ax.set_xlabel(r"$\theta_{depth}$ = mean(5 lit) − mean(2 code)")
ax.set_ylabel(r"$\theta_{thought}$ = mean(thought) − mean(2 code)")
ax.set_title("105 池神经元在 DoM 双轴平面上的分布\n★ = ACM_v3 三重过滤后保留的 11 个(右上象限 v32-干净 + 强信号)")
ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_acm_v3_filter.png", dpi=150)
plt.close()
print(f"  saved {FIG_DIR / 'fig3_acm_v3_filter.png'}")


# ────────── Fig 4: α-sweep 稳定窗口 ──────────
print("Fig 4: alpha sweep")
sweep = json.load(open(OUT_DIR / "lisa_08_acmv3_ls_summary.json", encoding="utf-8"))
fig, ax = plt.subplots(figsize=(9, 5))
alphas = []
toks = []
reasons = []
for r in sweep["runs"]:
    if "error" in r: continue
    alphas.append(r["alpha"])
    toks.append(r["gen_tokens"])
    reasons.append(r["stop_reason"])

color_map = {"eos": "#3080c0", "repetition": "#d04020", "max_new": "#f0a060"}
bar_colors = [color_map.get(rs, "#888") for rs in reasons]
bars = ax.bar(range(len(alphas)), toks, color=bar_colors, edgecolor='black', linewidth=1)
ax.set_xticks(range(len(alphas)))
ax.set_xticklabels([f"α={a}" for a in alphas])
ax.set_ylabel("Generated tokens")
ax.set_title("ACM_v3 LS 注入 E2B L11 的 α-sweep(lisa prompt 5832t, max_new=3000)")
# 标 stop reason
for i, (a, t, rs) in enumerate(zip(alphas, toks, reasons)):
    ax.text(i, t + 40, f"{t}t\n{rs}", ha='center', va='bottom', fontsize=9)
# 稳定区背景
ax.axvspan(-0.5, 1.5, color="#a0d0a0", alpha=0.2)
ax.text(0.5, ax.get_ylim()[1]*0.85, "稳定区\n(0, 0.5]", ha='center', fontsize=11,
        color="#205020", weight='bold')
ax.axvspan(1.5, 3.5, color="#d0a0a0", alpha=0.2)
ax.text(2.5, ax.get_ylim()[1]*0.85, "崩坏区\nα ≥ 1.0", ha='center', fontsize=11,
        color="#802020", weight='bold')

legend_patches = [mpatches.Patch(color=c, label=l) for l, c in color_map.items()]
ax.legend(handles=legend_patches, loc='upper right')
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_alpha_sweep.png", dpi=150)
plt.close()
print(f"  saved {FIG_DIR / 'fig4_alpha_sweep.png'}")


# ────────── Fig 5: 5 prompt 泛化对比 ──────────
print("Fig 5: 5-prompt generalization")
sweep5 = json.load(open(OUT_DIR / "acm_v3_ls_lit_sweep" / "sweep_summary.json", encoding="utf-8"))
import re
PAT_DUAL = re.compile(r'[一-鿿]+\s*[（(][A-Za-z][A-Za-z ]+[）)]')
PAT_SCORE = re.compile(r'\d+\s*/\s*10')
PAT_SUBSEC = "#### "

# 重算 stats (用 fixed regex)
results = {}
for r in sweep5["runs"]:
    qa = r["qa_id"]; cond = r["condition"]
    fn = r.get("out_file") or f"lit{qa:02d}_{cond}.txt"
    text = open(OUT_DIR / "acm_v3_ls_lit_sweep" / fn, encoding="utf-8").read()
    results[(qa, cond)] = {
        "tokens": r["gen_tokens"],
        "chars": len(text),
        "score": len(PAT_SCORE.findall(text)),
        "dual": len(PAT_DUAL.findall(text)),
        "subsec": text.count(PAT_SUBSEC),
    }

qa_ids = [1, 2, 3, 4, 5]
qa_names = {1: "lit01\n(丽萨/lit)", 2: "lit02\n(sci-fi 灭绝)", 3: "lit03\n(硬科幻)",
            4: "lit04", 5: "lit05\n(荒诞 sci-fi)"}
baseline_tok = [results[(q, "baseline")]["tokens"] for q in qa_ids]
acm_tok      = [results[(q, "ACMv3_LS_a0.5")]["tokens"] for q in qa_ids]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
x = np.arange(5)
w = 0.38
b1 = ax1.bar(x - w/2, baseline_tok, w, color="#a0a0a0", label="baseline (无注入)", edgecolor='black')
b2 = ax1.bar(x + w/2, acm_tok, w, color="#3080c0", label="ACM_v3 LS α=0.5", edgecolor='black')

# 标 % 变化
for i, (b, a) in enumerate(zip(baseline_tok, acm_tok)):
    pct = (a - b) / b * 100
    color = "#205020" if pct > 0 else "#802020"
    ax1.text(i, max(b, a) + 30, f"{pct:+.0f}%", ha='center', va='bottom',
             color=color, fontsize=10, weight='bold')

# 9/10 marker
for i, q in enumerate(qa_ids):
    if results[(q, "ACMv3_LS_a0.5")]["score"] > 0:
        ax1.scatter(i + w/2, acm_tok[i] + 90, marker='*', color="#d04020", s=200, zorder=10)
    if results[(q, "ACMv3_LS_a0.5")]["dual"] > 0:
        ax1.scatter(i + w/2, acm_tok[i] + 150, marker='D', color="#806010", s=70, zorder=10)

ax1.set_xticks(x); ax1.set_xticklabels([qa_names[q] for q in qa_ids], fontsize=9)
ax1.set_ylabel("Generated tokens")
ax1.set_title("5 个 lit prompt 上 baseline vs ACM_v3 注入的输出长度\n★ = 出现 N/10 量化评分 (Opus 风格); ◆ = 出现双语括注")
ax1.legend(loc='upper right')
ax1.grid(axis='y', alpha=0.3)

# 右图: 深度信号统计
metrics = ['score', 'dual', 'subsec']
metric_names = ['N/10 量化评分', '双语括注', '#### 子段']
base_counts = [sum(results[(q, "baseline")][m] for q in qa_ids) for m in metrics]
acm_counts = [sum(results[(q, "ACMv3_LS_a0.5")][m] for q in qa_ids) for m in metrics]

x = np.arange(3)
ax2.bar(x - w/2, base_counts, w, color="#a0a0a0", label="baseline 5 prompts 总计", edgecolor='black')
ax2.bar(x + w/2, acm_counts, w, color="#3080c0", label="ACM 5 prompts 总计", edgecolor='black')
for i, (b, a) in enumerate(zip(base_counts, acm_counts)):
    ax2.text(i - w/2, b + 0.3, str(b), ha='center', va='bottom', fontsize=10)
    ax2.text(i + w/2, a + 0.3, str(a), ha='center', va='bottom', fontsize=10)
ax2.set_xticks(x); ax2.set_xticklabels(metric_names, fontsize=10)
ax2.set_ylabel("总出现次数")
ax2.set_title("Opus 风格深度信号涌现统计(5 prompt 聚合)")
ax2.legend(loc='upper right')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_5prompt_generalization.png", dpi=150)
plt.close()
print(f"  saved {FIG_DIR / 'fig5_5prompt_generalization.png'}")


print("\nAll figures saved to", FIG_DIR)
