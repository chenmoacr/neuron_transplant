"""08_layer_analysis.py — 分析 31B 各层 functional 神经元分布,辅助选层

输出每层:
  - functional_xl_strong 数量
  - functional_token_focused 数量
  - 平均 down_norm (high = 强写入)
  - 平均 focus_down (high = 单义 down)
  - knowledge_strong 数量 (作为对比, 不参与选择)

判断标准:
  好层 = (功能神经元密度高) AND (down 写入强且单义) AND (不在 L0-L10 早期) AND (不在 L55-L59 晚期)
"""
import os, sys, sqlite3
sys.stdout.reconfigure(encoding="utf-8")
import json

DB = r"J:\amr\neuron_typology\31b\outputs\all_neurons_31b.db"

conn = sqlite3.connect(DB); cur = conn.cursor()

print(f"\n{'Layer':>5s}  {'XL_strong':>10s}  {'TokFoc':>7s}  {'Total Func':>10s}  "
      f"{'avg dn':>7s}  {'avg fd':>7s}  {'k_strong':>9s}  {'recommend':>10s}")
print("-" * 95)

# 收集每层 stats
records = []
for L in range(60):
    cur.execute("""
        SELECT v32_class, COUNT(*), AVG(down_norm), AVG(focus_down)
        FROM neurons
        WHERE layer = ? AND v32_class IN ('functional_xl_strong', 'functional_token_focused', 'knowledge_strong')
        GROUP BY v32_class
    """, (L,))
    rows = {r[0]: (r[1], r[2], r[3]) for r in cur.fetchall()}
    xl = rows.get('functional_xl_strong', (0, 0, 0))
    tf = rows.get('functional_token_focused', (0, 0, 0))
    ks = rows.get('knowledge_strong', (0, 0, 0))
    total_func = xl[0] + tf[0]
    # 平均 down_norm / focus_down 取两类加权平均
    if total_func > 0:
        avg_dn = (xl[1] * xl[0] + tf[1] * tf[0]) / total_func
        avg_fd = (xl[2] * xl[0] + tf[2] * tf[0]) / total_func
    else:
        avg_dn = avg_fd = 0
    records.append({
        "L": L, "xl_strong": xl[0], "tok_focused": tf[0],
        "total_func": total_func, "avg_dn": avg_dn, "avg_fd": avg_fd,
        "k_strong": ks[0],
    })

# 评分: 选层评分函数
# 偏好中段 (L18-L42), 偏好高 dn, 偏好高 fd (单义), 避开晚期(L50+) 和早期(L0-12)
for r in records:
    L = r["L"]
    # 位置分: 偏好 L18-L42, 反对 L0-L12 和 L52-L59
    if L < 14:
        pos_score = 0
    elif L < 18:
        pos_score = 0.5
    elif L <= 42:
        pos_score = 1.0
    elif L <= 50:
        pos_score = 0.6
    else:
        pos_score = 0.2
    # 综合
    func_density = r["total_func"] / 1000.0   # 归一化
    quality = r["avg_dn"] * r["avg_fd"]        # 写入强度 × 单义性
    score = pos_score * func_density * quality
    r["score"] = score
    rec = "★★★" if score > 8 else ("★★" if score > 4 else ("★" if score > 2 else ""))
    print(f"  L{L:>3d}  {r['xl_strong']:>10d}  {r['tok_focused']:>7d}  {r['total_func']:>10d}  "
          f"{r['avg_dn']:>7.3f}  {r['avg_fd']:>7.3f}  {r['k_strong']:>9d}  {rec:>10s}")

# Top 10 推荐层
records.sort(key=lambda r: -r["score"])
print(f"\n{'='*60}")
print("  Top 10 layers by combined score")
print(f"{'='*60}")
print(f"  {'L':>5s}  {'total_func':>10s}  {'avg_dn':>7s}  {'avg_fd':>7s}  {'score':>8s}")
for r in records[:10]:
    print(f"  L{r['L']:>3d}  {r['total_func']:>10d}  {r['avg_dn']:>7.3f}  {r['avg_fd']:>7.3f}  {r['score']:>8.2f}")

import json
out = r"J:\amr\neuron_transplant\outputs\layer_scores.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump({"per_layer": records}, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {out}")
conn.close()
