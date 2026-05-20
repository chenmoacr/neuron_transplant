"""38_classify_downstream_readers.py — 把 37 号产出的下游 reader 喂给类型学 DB

目的: 在 105 个 functional 源的下游 reader 中, 找出 v32_class ∈
     {knowledge_strong, knowledge_topic} 的"知识性"接收者. 这是用户要的:
     "功能性神经元(无知识)下游对其残差写入感兴趣的知识神经元".

输入:
  J:/amr/neuron_transplant/outputs/downstream_links_105.json (从 37 号)
  J:/amr/neuron_typology/31b/outputs/all_neurons_31b.db (1.29M 神经元 v32_class)

输出:
  J:/amr/neuron_transplant/outputs/downstream_links_105_classified.json
  + stdout: 功能源 → 知识下游 的链路对清单
"""
import os, sys, json, sqlite3
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(r"J:\amr")
LINKS_PATH = ROOT / "neuron_transplant" / "outputs" / "downstream_links_105.json"
DB_PATH    = ROOT / "neuron_typology" / "31b" / "outputs" / "all_neurons_31b.db"
OUT_PATH   = ROOT / "neuron_transplant" / "outputs" / "downstream_links_105_classified.json"

COS_MIN = 0.10   # 单源 reader 的 abs(cos) 阈值, ~7σ 仍是强信号

def main():
    print("[load] links + typology DB", flush=True)
    links = json.load(open(LINKS_PATH, encoding="utf-8"))
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()

    # 收集所有需要查询的 (L, n) -- 包括 hub readers (低 cos 也要分类)
    need = set()
    for s in links["per_source"]:
        for r in s["top_gate_readers"]:
            if abs(r["cos"]) >= COS_MIN:
                need.add((r["L"], r["n"]))
        for r in s["top_up_readers"]:
            if abs(r["cos"]) >= COS_MIN:
                need.add((r["L"], r["n"]))
    # hub 即使 cos < threshold 也要分类
    for h in links["hub_readers_gate"] + links["hub_readers_up"]:
        need.add((h["L"], h["n"]))
    print(f"  unique downstream (L,n) to classify: {len(need)}", flush=True)

    # 批量查询 v32_class
    cls_map = {}
    # 分批查避免 SQL 长度限制
    need_list = list(need)
    B = 500
    for i in range(0, len(need_list), B):
        batch = need_list[i:i+B]
        ph = ",".join("(?, ?)" for _ in batch)
        flat = [v for pair in batch for v in pair]
        cur.execute(
            f"SELECT layer, neuron, v32_class, predicted_class, complexity, focus_gate, focus_down, align "
            f"FROM neurons WHERE (layer, neuron) IN (VALUES {ph})", flat
        )
        def r4(x): return round(x, 4) if x is not None else None
        for L, n, v32, pc, cx, fg, fd, al in cur.fetchall():
            cls_map[(L, n)] = {
                "v32_class": v32, "predicted_class": pc,
                "complexity": r4(cx),
                "focus_gate": r4(fg), "focus_down": r4(fd),
                "align": r4(al),
            }
    print(f"  classified: {len(cls_map)} / {len(need)}", flush=True)

    # 同样查询所有 105 个源的类型
    src_cls = {}
    src_list = [(s["src_layer"], s["src_neuron"]) for s in links["per_source"]]
    for i in range(0, len(src_list), B):
        batch = src_list[i:i+B]
        ph = ",".join("(?, ?)" for _ in batch)
        flat = [v for pair in batch for v in pair]
        cur.execute(
            f"SELECT layer, neuron, v32_class, predicted_class, complexity "
            f"FROM neurons WHERE (layer, neuron) IN (VALUES {ph})", flat
        )
        for L, n, v32, pc, cx in cur.fetchall():
            src_cls[(L, n)] = {"v32_class": v32, "predicted_class": pc,
                               "complexity": round(cx, 4) if cx is not None else None}

    # 构建分类后的链路
    KNOWLEDGE_CLASSES = {"knowledge_strong", "knowledge_topic"}
    func_to_knowledge_pairs = []  # functional 源 → knowledge 下游
    func_to_func_pairs = []        # functional 源 → functional 下游
    func_to_mixed_pairs = []

    per_src_classified = []
    for s in links["per_source"]:
        src_key = (s["src_layer"], s["src_neuron"])
        sc = src_cls.get(src_key, {"v32_class": "?"})
        new_entry = {
            **s,
            "src_v32_class": sc["v32_class"],
            "src_complexity": sc.get("complexity"),
        }
        # 给每个 reader 加类
        for arm in ("top_gate_readers", "top_up_readers"):
            for r in new_entry[arm]:
                info = cls_map.get((r["L"], r["n"]))
                if info:
                    r.update(info)
        per_src_classified.append(new_entry)

        # 抽取 functional 源 → knowledge 下游
        is_func_src = sc.get("v32_class", "").startswith("functional")
        if is_func_src and s["has_downstream"]:
            seen = set()
            for arm_name, arm in (("gate","top_gate_readers"), ("up","top_up_readers")):
                for r in new_entry[arm]:
                    if abs(r["cos"]) < COS_MIN: continue
                    info = cls_map.get((r["L"], r["n"]))
                    if not info: continue
                    key = (r["L"], r["n"], arm_name)
                    if key in seen: continue
                    seen.add(key)
                    pair = {
                        "src": f"L{s['src_layer']}#{s['src_neuron']}",
                        "src_group": s["src_group"],
                        "src_v32_class": sc["v32_class"],
                        "arm": arm_name,
                        "dst": f"L{r['L']}#{r['n']}",
                        "dst_v32_class": info["v32_class"],
                        "dst_predicted": info["predicted_class"],
                        "cos": r["cos"],
                        "dst_complexity": info["complexity"],
                        "dst_focus_gate": info["focus_gate"],
                        "dst_focus_down": info["focus_down"],
                    }
                    if info["v32_class"] in KNOWLEDGE_CLASSES:
                        func_to_knowledge_pairs.append(pair)
                    elif info["v32_class"].startswith("functional"):
                        func_to_func_pairs.append(pair)
                    elif "mixed" in info["v32_class"] or "uncertain" in info["v32_class"]:
                        func_to_mixed_pairs.append(pair)

    func_to_knowledge_pairs.sort(key=lambda x: -abs(x["cos"]))
    func_to_func_pairs.sort(key=lambda x: -abs(x["cos"]))

    # Hub readers v32_class 标注
    for h in links["hub_readers_gate"]:
        info = cls_map.get((h["L"], h["n"]))
        h.update(info or {})
    for h in links["hub_readers_up"]:
        info = cls_map.get((h["L"], h["n"]))
        h.update(info or {})

    out = {
        "meta": {
            **links["meta"],
            "cos_min_threshold": COS_MIN,
            "summary": {
                "n_func_to_knowledge_pairs": len(func_to_knowledge_pairs),
                "n_func_to_func_pairs": len(func_to_func_pairs),
                "n_func_to_mixed_pairs": len(func_to_mixed_pairs),
                "n_unique_dst_classified": len(cls_map),
                "n_sources_classified": len(src_cls),
            },
        },
        "func_to_knowledge_pairs": func_to_knowledge_pairs,
        "func_to_func_pairs_top50": func_to_func_pairs[:50],
        "hub_readers_gate": links["hub_readers_gate"],
        "hub_readers_up": links["hub_readers_up"],
        "per_source": per_src_classified,
    }
    json.dump(out, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[save] {OUT_PATH}", flush=True)

    # stdout 摘要
    print(f"\n========== 105 池源的 v32_class 分布 ==========")
    cnt = Counter(src_cls[k]["v32_class"] for k in src_cls)
    for k, v in cnt.most_common():
        print(f"  {k}: {v}")

    print(f"\n========== 全部下游 reader 的 v32_class 分布 "
          f"(|cos|>={COS_MIN}, {len(cls_map)} unique) ==========")
    rd_cnt = Counter(info["v32_class"] for info in cls_map.values())
    for k, v in rd_cnt.most_common():
        print(f"  {k}: {v}")

    print(f"\n========== Functional 源 → KNOWLEDGE 下游 (按 |cos| 排) "
          f"共 {len(func_to_knowledge_pairs)} 对 ==========")
    for p in func_to_knowledge_pairs[:30]:
        sign = "+" if p["cos"] > 0 else "-"
        print(f"  {p['src']:<10s} ({p['src_group']:<18s} {p['src_v32_class']:<28s})  "
              f"→[{p['arm']}, cos={sign}{abs(p['cos']):.3f}]→  "
              f"{p['dst']:<10s} {p['dst_v32_class']}")

    print(f"\n========== Hub readers 类型标注 (gate-side, count>=2) ==========")
    for h in links["hub_readers_gate"][:15]:
        v32 = h.get("v32_class", "?")
        print(f"  L{h['L']}#{h['n']:<5d}  count={h['count']}  v32={v32}")

    print(f"\n========== Hub readers 类型标注 (up-side, count>=2) ==========")
    for h in links["hub_readers_up"][:15]:
        v32 = h.get("v32_class", "?")
        print(f"  L{h['L']}#{h['n']:<5d}  count={h['count']}  v32={v32}")


if __name__ == "__main__":
    main()
