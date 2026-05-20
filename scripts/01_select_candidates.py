"""01_select_candidates.py — 从 31B typology DB 选 16 个候选神经元

筛选条件:
  - v32_class = 'functional_xl_strong' (强广播功能神经元)
  - down_norm > 1.5 (强写入)
  - focus_gate ∈ [0.2, 0.7] (适度 sparse 激活, 避免太密集)
  - focus_down ∈ [0.2, 0.7]
  - layer ∈ [30, 50] (中后期层, 功能成熟)
  - 单义性: 既不是顶级 polysemantic, 也不是死神经元 → 用 complexity 中位数附近的

输出:
  outputs/candidates_16.json
"""
import os, sys, json, sqlite3
sys.stdout.reconfigure(encoding="utf-8")

DB = r"J:\amr\neuron_typology\31b\outputs\all_neurons_31b.db"
OUT = r"J:\amr\neuron_transplant\outputs\candidates_16.json"
N_SELECT = 16

conn = sqlite3.connect(DB)
cur = conn.cursor()

# 候选池 — 31B 上 functional_xl_strong 的 focus_gate avg=0.04, 实际范围窄, 不能直接套 0.2 阈值
# 改用 (down_norm * fg * fd) 作综合分, 取 top-200
cur.execute("""
    SELECT layer, neuron, focus_gate, focus_down, align, gate_norm, down_norm, v32_class, complexity
    FROM neurons
    WHERE v32_class = 'functional_xl_strong'
      AND layer BETWEEN 30 AND 50
      AND focus_gate >= 0.05
      AND focus_down >= 0.3
      AND focus_down <= 0.85          -- 避开 down 极端单峰 (例如 fd=0.99 的几乎纯单 token 神经元)
      AND down_norm >= 1.0
    ORDER BY (down_norm * focus_gate * focus_down) DESC
    LIMIT 200
""")
pool = cur.fetchall()
print(f"Candidate pool size: {len(pool)}")

# 从 functional_clusters.json 加载,排除 cluster_size>=2 的成员(我们要 singleton 不需要簇配合)
clus_path = r"J:\amr\neuron_typology\31b\outputs\functional_clusters.json"
clus = json.load(open(clus_path, "r", encoding="utf-8"))
in_cluster = set()
for c in clus["clusters"]:
    if c["size"] >= 2:
        for m in c["members"]:
            in_cluster.add(m)
print(f"31B functional cluster members (size>=2): {len(in_cluster)}")

# 过滤掉 cluster 成员, 选 N_SELECT 个
filtered = []
for row in pool:
    L, n = row[0], row[1]
    nid = f"L{L}#{n}"
    if nid not in in_cluster:
        filtered.append(row + (nid,))
    if len(filtered) >= N_SELECT:
        break

if len(filtered) < N_SELECT:
    print(f"[warn] only {len(filtered)} after cluster filter, relaxing to use cluster members too...")
    filtered = []
    for row in pool[:N_SELECT]:
        L, n = row[0], row[1]
        filtered.append(row + (f"L{L}#{n}",))

print(f"\nSelected {len(filtered)} neurons:")
print(f"  {'idx':>3s}  {'id':>10s}  {'fg':>5s}  {'fd':>5s}  {'al':>6s}  {'gn':>5s}  {'dn':>5s}  {'cplx':>6s}")
candidates = []
for i, row in enumerate(filtered):
    L, n, fg, fd, al, gn, dn, cls, cplx, nid = row
    candidates.append({
        "idx": i,
        "layer": L,
        "neuron": n,
        "id": nid,
        "focus_gate": fg,
        "focus_down": fd,
        "align": al,
        "gate_norm": gn,
        "down_norm": dn,
        "v32_class": cls,
        "complexity": cplx,
    })
    print(f"  {i:>3d}  {nid:>10s}  {fg:.3f}  {fd:.3f}  {al:+.3f}  {gn:.2f}  {dn:.2f}  {cplx or 0:.4f}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump({"n": len(candidates), "candidates": candidates}, f, ensure_ascii=False, indent=2)
print(f"\nsaved: {OUT}")
conn.close()
