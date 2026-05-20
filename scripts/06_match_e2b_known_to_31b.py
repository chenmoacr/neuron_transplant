"""06_match_e2b_known_to_31b.py — 把 74 个实机验证过的 E2B 功能神经元 (neurons.json) 跟 31B 匹配

E2B side:
  从 J:/amr/amr_wtf/chat/neurons.json 读 74 个 (layer, index, tier, region, label)
  对每个: 从 E2B 模型直接 read W_gate[L, idx, :] 和 W_down[L, :, idx]
            投到 vocab → top-K → softmax 加权平均 E2B embed → 1536 维 fingerprint

31B side:
  按层 streaming, 只考虑 v32_class ∈ {functional_xl_strong, functional_token_focused, functional_xl_weak}
  对每个 31B 神经元: 同样的方式做 1536 维 fingerprint (用 E2B embed 作公共空间)

匹配:
  similarity(e, c) = (cos(gate_e, gate_c) + cos(down_e, down_c)) / 2
  对每个 E2B 给 top-3 最相似的 31B

输出:
  outputs/e2b_known_to_31b_matches.json
  outputs/e2b_known_to_31b_matches.txt  (易读 report)
"""
import os, sys, json, struct, sqlite3, time
sys.stdout.reconfigure(encoding="utf-8")
import torch
import torch.nn.functional as F

NEURONS_JSON = r"J:\amr\amr_wtf\chat\neurons.json"
DB_31B   = r"J:\amr\neuron_typology\31b\outputs\all_neurons_31b.db"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
OUT_JSON  = r"J:\amr\neuron_transplant\outputs\e2b_known_to_31b_matches.json"
OUT_TXT   = r"J:\amr\neuron_transplant\outputs\e2b_known_to_31b_matches.txt"
DEVICE = "cuda:0"
K = 30
TOP_MATCHES = 5    # 每个 E2B 取 top-5


# ─── Safetensors raw read helpers ─────────────────────────────
DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
INDEX_JSON_31B = os.path.join(MODEL_31B, "model.safetensors.index.json")
with open(INDEX_JSON_31B, "r", encoding="utf-8") as f:
    weight_map_31b = json.load(f)["weight_map"]
shard_cache = {}
def raw_read_31b(key):
    if key not in weight_map_31b: return None
    sn = weight_map_31b[key]
    if sn not in shard_cache:
        p = os.path.join(MODEL_31B, sn)
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        hdr.pop("__metadata__", None)
        shard_cache[sn] = (hdr, hlen, p)
    hdr, hlen, p = shard_cache[sn]
    m = hdr[key]
    s = 8 + hlen + m["data_offsets"][0]
    sz = m["data_offsets"][1] - m["data_offsets"][0]
    with open(p, "rb") as f:
        f.seek(s); raw = f.read(sz)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[m["dtype"]]).reshape(m["shape"])

E2B_SAFETENSORS = os.path.join(MODEL_E2B, "model.safetensors")
with open(E2B_SAFETENSORS, "rb") as f:
    hlen_e2b = struct.unpack("<Q", f.read(8))[0]
    hdr_e2b = json.loads(f.read(hlen_e2b).decode("utf-8"))
    hdr_e2b.pop("__metadata__", None)
def raw_read_e2b(key):
    m = hdr_e2b[key]
    s = 8 + hlen_e2b + m["data_offsets"][0]
    sz = m["data_offsets"][1] - m["data_offsets"][0]
    with open(E2B_SAFETENSORS, "rb") as f:
        f.seek(s); raw = f.read(sz)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[m["dtype"]]).reshape(m["shape"])


# ─── Load embeds ───────────────────────────────────────────
print("[1] Load embeds...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
V_e, H_e = embed_e2b.shape
V_3, H_3 = embed_31b.shape
print(f"    E2B embed: {(V_e, H_e)}, 31B embed: {(V_3, H_3)}")
assert V_e == V_3
embed_e2b_T = embed_e2b.T.contiguous()
embed_31b_T = embed_31b.T.contiguous()


# ─── Load 74 known E2B neurons ─────────────────────────────
print("\n[2] Load 74 known E2B neurons from neurons.json...", flush=True)
with open(NEURONS_JSON, "r", encoding="utf-8") as f:
    nj = json.load(f)
known = nj["known_neurons"]
print(f"    {len(known)} neurons loaded")
# Build E2B fingerprints
N_E = len(known)
gate_e2b_fps = torch.zeros(N_E, H_e, device=DEVICE)
down_e2b_fps = torch.zeros(N_E, H_e, device=DEVICE)
e2b_top_records = []   # (gate_top_tokens, down_top_tokens) for inspection

# 先把所有需要的 E2B layers 抓出来 → 一次性 load
from collections import defaultdict
by_e2b_layer = defaultdict(list)
for i, n in enumerate(known):
    by_e2b_layer[n["layer"]].append((i, n["index"]))

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)

for L, items in sorted(by_e2b_layer.items()):
    W_gate = raw_read_e2b(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()
    W_down = raw_read_e2b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    for fp_idx, neuron_idx in items:
        g_row = W_gate[neuron_idx]                  # [H_e]
        d_col = W_down[:, neuron_idx]
        g_logits = g_row @ embed_e2b_T              # [V]
        d_logits = d_col @ embed_e2b_T
        g_vals, g_ids = g_logits.topk(K)
        d_vals, d_ids = d_logits.topk(K)
        g_w = torch.softmax(g_vals, dim=0)
        d_w = torch.softmax(d_vals, dim=0)
        g_fp = (g_w.unsqueeze(1) * embed_e2b[g_ids]).sum(0)
        d_fp = (d_w.unsqueeze(1) * embed_e2b[d_ids]).sum(0)
        gate_e2b_fps[fp_idx] = F.normalize(g_fp, dim=0)
        down_e2b_fps[fp_idx] = F.normalize(d_fp, dim=0)
        e2b_top_records.append({
            "gate_top": [tok.decode([t.item()]) for t in g_ids[:10]],
            "down_top": [tok.decode([t.item()]) for t in d_ids[:10]],
        })
    del W_gate, W_down
    torch.cuda.empty_cache()
print(f"    E2B fingerprints ready: gate {tuple(gate_e2b_fps.shape)}, down {tuple(down_e2b_fps.shape)}")


# ─── Load 31B functional neuron list from DB ─────────────────
print("\n[3] Load 31B functional neurons list from DB...", flush=True)
conn = sqlite3.connect(DB_31B); cur = conn.cursor()
cur.execute("""
    SELECT layer, neuron, v32_class, focus_gate, focus_down, down_norm
    FROM neurons
    WHERE v32_class IN ('functional_xl_strong', 'functional_token_focused')
    ORDER BY layer, neuron
""")
# 限制类别(去掉 functional_xl_weak, 因为它有 961K 个太多), 改用 strong + token_focused (170K)
funcs_31b = cur.fetchall()
print(f"    31B functional_xl_strong + token_focused: {len(funcs_31b)}")
by_layer = defaultdict(list)
for L, n, cls, fg, fd, dn in funcs_31b:
    by_layer[L].append({"neuron": n, "class": cls, "fg": fg, "fd": fd, "dn": dn})
print(f"    layers covered: {len(by_layer)} (L0..L59)")


# ─── Stream 31B layers, compute fingerprints, accumulate matches ──
print("\n[4] Stream 31B layers and match...", flush=True)
matches = [[] for _ in range(N_E)]   # list of dicts
t0 = time.time()

for L in sorted(by_layer.keys()):
    rows = by_layer[L]
    func_idx = torch.tensor([r["neuron"] for r in rows], dtype=torch.long, device=DEVICE)
    W_gate = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight")
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight")
    if W_gate is None or W_down is None:
        continue
    gate_rows = W_gate.to(DEVICE).float().index_select(0, func_idx)   # [N_f, H_3]
    down_cols = W_down.to(DEVICE).float().index_select(1, func_idx).T.contiguous()
    N_f = gate_rows.shape[0]

    CHUNK = 512
    gate_31b_fps = torch.zeros(N_f, H_e, device=DEVICE)
    down_31b_fps = torch.zeros(N_f, H_e, device=DEVICE)
    for s in range(0, N_f, CHUNK):
        e = min(s + CHUNK, N_f)
        g_logits = gate_rows[s:e] @ embed_31b_T
        d_logits = down_cols[s:e] @ embed_31b_T
        g_vals, g_ids = g_logits.topk(K, dim=1)
        d_vals, d_ids = d_logits.topk(K, dim=1)
        g_w = torch.softmax(g_vals, dim=1)
        d_w = torch.softmax(d_vals, dim=1)
        g_fp = (g_w.unsqueeze(-1) * embed_e2b[g_ids]).sum(1)
        d_fp = (d_w.unsqueeze(-1) * embed_e2b[d_ids]).sum(1)
        gate_31b_fps[s:e] = F.normalize(g_fp, dim=1)
        down_31b_fps[s:e] = F.normalize(d_fp, dim=1)
        del g_logits, d_logits

    gate_sim = gate_e2b_fps @ gate_31b_fps.T   # [74, N_f]
    down_sim = down_e2b_fps @ down_31b_fps.T
    total_sim = (gate_sim + down_sim) / 2

    top_vals, top_idx = total_sim.topk(min(TOP_MATCHES, N_f), dim=1)
    for i in range(N_E):
        for k in range(top_vals.shape[1]):
            j = top_idx[i, k].item()
            matches[i].append({
                "sim_total": top_vals[i, k].item(),
                "gate_sim": gate_sim[i, j].item(),
                "down_sim": down_sim[i, j].item(),
                "layer": L, "neuron": rows[j]["neuron"], "class": rows[j]["class"],
                "fg": rows[j]["fg"], "fd": rows[j]["fd"], "dn": rows[j]["dn"],
            })
    del W_gate, W_down, gate_rows, down_cols, gate_31b_fps, down_31b_fps, gate_sim, down_sim
    torch.cuda.empty_cache()
    elapsed = time.time() - t0
    print(f"    L{L:>2}  {N_f:>5d} 31B funcs  elapsed={elapsed:.1f}s")


# ─── Sort and pick global top per E2B ───────────────────────
print(f"\n[5] Aggregate & sort...", flush=True)
final = []
for i, n in enumerate(known):
    matches[i].sort(key=lambda x: -x["sim_total"])
    # 顺便抽个 gate/down 的具体 31B top token (重 read 一次最 top 的)
    final.append({
        "e2b_id": n["id"],
        "e2b_layer": n["layer"],
        "e2b_index": n["index"],
        "tier": n["tier"],
        "region": n["region"],
        "label": n["label"],
        "default_gain": n["default_gain"],
        "e2b_gate_top_tokens": e2b_top_records[i]["gate_top"],
        "e2b_down_top_tokens": e2b_top_records[i]["down_top"],
        "top_matches_31b": matches[i][:TOP_MATCHES],
    })


# ─── For each top-1 match, read 31B neuron's actual gate/down tokens for verification ──
print(f"\n[6] Verify top-1 matches by reading their 31B gate/down top tokens...", flush=True)
# Group needed (L, neuron) per top-1
needed_31b = defaultdict(list)
for i, m in enumerate(final):
    bm = m["top_matches_31b"][0]
    needed_31b[bm["layer"]].append((i, bm["neuron"]))

verify_31b = {}
for L, items in needed_31b.items():
    W_gate = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight")
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight")
    if W_gate is None: continue
    W_gate = W_gate.to(DEVICE).float()
    W_down = W_down.to(DEVICE).float()
    for fp_i, n_idx in items:
        g_row = W_gate[n_idx]
        d_col = W_down[:, n_idx]
        g_logits = g_row @ embed_31b_T
        d_logits = d_col @ embed_31b_T
        _, g_ids = g_logits.topk(10)
        _, d_ids = d_logits.topk(10)
        verify_31b[(L, n_idx)] = {
            "gate_top": [tok.decode([t.item()]) for t in g_ids],
            "down_top": [tok.decode([t.item()]) for t in d_ids],
        }
    del W_gate, W_down
    torch.cuda.empty_cache()

for m in final:
    bm = m["top_matches_31b"][0]
    key = (bm["layer"], bm["neuron"])
    if key in verify_31b:
        m["match_31b_gate_top"] = verify_31b[key]["gate_top"]
        m["match_31b_down_top"] = verify_31b[key]["down_top"]


# ─── Save & report ─────────────────────────────────────────
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({"n_e2b": N_E, "K": K, "top_matches": TOP_MATCHES, "matches": final}, f, ensure_ascii=False, indent=2)
print(f"  saved {OUT_JSON}")


print(f"\n{'='*100}")
print(f"  Best-match similarity distribution (top-1 per E2B)")
print(f"{'='*100}")
best = [m["top_matches_31b"][0]["sim_total"] for m in final]
best.sort(reverse=True)
print(f"  N={len(best)}, min={min(best):.3f}, mean={sum(best)/len(best):.3f}, max={max(best):.3f}")
print(f"  >0.7: {sum(1 for b in best if b>0.7)}/{len(best)}")
print(f"  >0.5: {sum(1 for b in best if b>0.5)}/{len(best)}")
print(f"  >0.3: {sum(1 for b in best if b>0.3)}/{len(best)}")


# 按 tier 分组打印
print(f"\n{'='*100}\n  Detailed matches by tier\n{'='*100}\n")
report_lines = []
for tier in ["verified", "thought_quality", "general", "lit", "guided_diff", "math", "candidate"]:
    grp = [m for m in final if m["tier"] == tier]
    if not grp: continue
    grp.sort(key=lambda m: -m["top_matches_31b"][0]["sim_total"])
    header = f"\n──────────────── tier: {tier} ({len(grp)} neurons) ────────────────"
    print(header); report_lines.append(header)
    for m in grp:
        bm = m["top_matches_31b"][0]
        # 简短
        e_gate_short = " | ".join(repr(t) for t in m["e2b_gate_top_tokens"][:5])
        m_gate_short = " | ".join(repr(t) for t in m.get("match_31b_gate_top", [])[:5])
        e_down_short = " | ".join(repr(t) for t in m["e2b_down_top_tokens"][:5])
        m_down_short = " | ".join(repr(t) for t in m.get("match_31b_down_top", [])[:5])
        line1 = f"\n  {m['e2b_id']:>10s}  →  31B L{bm['layer']:>2}#{bm['neuron']:<5d}  sim={bm['sim_total']:.3f} (g={bm['gate_sim']:.3f}, d={bm['down_sim']:.3f})"
        line2 = f"     label:  {m['label'][:80]}"
        line3 = f"     E2B G: {e_gate_short}"
        line4 = f"     31B G: {m_gate_short}"
        line5 = f"     E2B D: {e_down_short}"
        line6 = f"     31B D: {m_down_short}"
        for L in [line1, line2, line3, line4, line5, line6]:
            print(L)
            report_lines.append(L)


with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print(f"\n[saved text report] {OUT_TXT}")
conn.close()
print("\n[Done]")
