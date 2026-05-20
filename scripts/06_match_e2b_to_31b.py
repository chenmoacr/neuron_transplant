"""06_match_e2b_to_31b.py — 把 540 个 E2B annotated functional neurons 跟 31B 神经元做跨模型匹配

匹配方法 (vocab-shared fingerprint in E2B embed space):
  E2B 神经元 e 的 fingerprint:
    G_e = normalize(sum_t softmax(proj_t) · E2B_embed[token_id(t)])  for gate_top_push
    D_e = normalize(sum_t softmax(proj_t) · E2B_embed[token_id(t)])  for down_top_push

  31B 神经元 c 的 fingerprint:
    g_c = W_gate_31b[L, c, :] ∈ R^5376
    g_logits = g_c @ embed_31b.T ∈ R^V
    top-K_ids, top-K_vals = topk(g_logits, K=30)
    G_c = normalize(sum softmax(top-K_vals) · E2B_embed[top-K_ids])  ∈ R^1536  ← 用 E2B embed!
    同样算 D_c

  similarity(e, c) = (cos(G_e, G_c) + cos(D_e, D_c)) / 2

筛选: 只考虑 31B 上 v32_class ∈ {functional_xl_strong, functional_token_focused, functional_xl_weak} 的神经元
       (约 1.13M 个 — 实际计算时按层 streaming)

输出:
  outputs/e2b_to_31b_matches.json
"""
import os, sys, json, struct, sqlite3
sys.stdout.reconfigure(encoding="utf-8")
import torch
import torch.nn.functional as F

E2B_ANN  = r"J:\amr\neuron_typology\e2b\annotations\functional_annotated.jsonl"
DB_31B   = r"J:\amr\neuron_typology\31b\outputs\all_neurons_31b.db"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
OUT_JSON  = r"J:\amr\neuron_transplant\outputs\e2b_to_31b_matches.json"
DEVICE = "cuda:0"
K = 30           # top-K vocab tokens used for fingerprint
TOP_MATCHES = 3  # 每个 E2B 神经元的 top-N 匹配数

# safetensors raw read helpers
INDEX_JSON_31B = os.path.join(MODEL_31B, "model.safetensors.index.json")
with open(INDEX_JSON_31B, "r", encoding="utf-8") as f:
    index_31b = json.load(f)
weight_map_31b = index_31b["weight_map"]

DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
shard_cache = {}
def raw_read_31b(tensor_key):
    if tensor_key not in weight_map_31b:
        return None
    shard_name = weight_map_31b[tensor_key]
    if shard_name not in shard_cache:
        path = os.path.join(MODEL_31B, shard_name)
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        hdr.pop("__metadata__", None)
        shard_cache[shard_name] = (hdr, hlen, path)
    hdr, hlen, path = shard_cache[shard_name]
    meta = hdr[tensor_key]
    start = 8 + hlen + meta["data_offsets"][0]
    size  = meta["data_offsets"][1] - meta["data_offsets"][0]
    with open(path, "rb") as f:
        f.seek(start); raw = f.read(size)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[meta["dtype"]]).reshape(meta["shape"])

E2B_SAFETENSORS = os.path.join(MODEL_E2B, "model.safetensors")
with open(E2B_SAFETENSORS, "rb") as f:
    hlen_e2b = struct.unpack("<Q", f.read(8))[0]
    hdr_e2b = json.loads(f.read(hlen_e2b).decode("utf-8"))
    hdr_e2b.pop("__metadata__", None)
def raw_read_e2b(tensor_key):
    meta = hdr_e2b[tensor_key]
    start = 8 + hlen_e2b + meta["data_offsets"][0]
    size  = meta["data_offsets"][1] - meta["data_offsets"][0]
    with open(E2B_SAFETENSORS, "rb") as f:
        f.seek(start); raw = f.read(size)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[meta["dtype"]]).reshape(meta["shape"])


# ─── Load embeds ────────────────────────────────────────────────
print("[1] Load embeds (E2B 1536 dim, 31B 5376 dim)...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
V_e, H_e = embed_e2b.shape
V_3, H_3 = embed_31b.shape
print(f"    E2B embed: {(V_e, H_e)}, 31B embed: {(V_3, H_3)}")
assert V_e == V_3, f"vocab mismatch: {V_e} vs {V_3}"
embed_31b_T = embed_31b.T.contiguous()   # [H_3, V] for fast matmul


# ─── Load E2B annotations ───────────────────────────────────────
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)

print("[2] Load 540 E2B annotated neurons and build fingerprints...", flush=True)
e2b_rows = []
with open(E2B_ANN, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            e2b_rows.append(json.loads(line))
print(f"    {len(e2b_rows)} E2B annotated neurons loaded")

def build_e2b_fp(top_list):
    """top_list: [{'tok':str,'proj':float}, ...]; return [H_e] tensor"""
    # 把 token str → token id (用 E2B tokenizer)
    ids, projs = [], []
    for entry in top_list:
        t = entry["tok"]
        # encode 这个 token (不加 special tokens), 取第一个 id
        encoded = tok(t, add_special_tokens=False).input_ids
        if len(encoded) >= 1:
            ids.append(encoded[0])
            projs.append(entry["proj"])
    if not ids: return torch.zeros(H_e, device=DEVICE)
    ids_t = torch.tensor(ids, device=DEVICE)
    projs_t = torch.tensor(projs, device=DEVICE)
    w = torch.softmax(projs_t, dim=0)
    fp = (w.unsqueeze(1) * embed_e2b[ids_t]).sum(0)
    return F.normalize(fp, dim=0)

N_E2B = len(e2b_rows)
gate_e2b_fps = torch.zeros(N_E2B, H_e, device=DEVICE)
down_e2b_fps = torch.zeros(N_E2B, H_e, device=DEVICE)
for i, r in enumerate(e2b_rows):
    gate_e2b_fps[i] = build_e2b_fp(r["gate_top_push"])
    down_e2b_fps[i] = build_e2b_fp(r["down_top_push"])
print(f"    E2B gate fps: {gate_e2b_fps.shape}, down fps: {down_e2b_fps.shape}")


# ─── 31B: iterate layers, compute fingerprints, accumulate top matches ──
print("\n[3] Iterate 31B layers, compute fingerprints, match...", flush=True)

# 加载 31B 的 functional 神经元 (v32_class ∈ ...) 名单
conn = sqlite3.connect(DB_31B); cur = conn.cursor()
cur.execute("""
    SELECT layer, neuron, v32_class, focus_gate, focus_down, down_norm
    FROM neurons
    WHERE v32_class IN ('functional_xl_strong', 'functional_token_focused', 'functional_xl_weak')
    ORDER BY layer, neuron
""")
funcs_31b = cur.fetchall()
print(f"    31B functional neurons in DB: {len(funcs_31b)}")
# 按 layer 分组
by_layer = {}
for L, n, cls, fg, fd, dn in funcs_31b:
    by_layer.setdefault(L, []).append({"neuron": n, "class": cls, "fg": fg, "fd": fd, "dn": dn})
print(f"    layers used: {len(by_layer)}")

# 每个 E2B 神经元的 running top-K matches
# matches[i] = list of (sim, layer, neuron, class, gate_sim, down_sim)
matches = [[] for _ in range(N_E2B)]

import time
t_start = time.time()
for L in sorted(by_layer.keys()):
    rows = by_layer[L]
    n_neurons_layer = len(rows)

    # Load 31B layer weights
    W_gate = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight")
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight")
    if W_gate is None or W_down is None:
        continue
    inter = W_gate.shape[0]
    # 把每层的 functional 神经元 index 取出
    func_idx = torch.tensor([r["neuron"] for r in rows], dtype=torch.long, device=DEVICE)

    # Only need these neurons' rows
    gate_rows = W_gate.to(DEVICE).float()[func_idx]   # [N_func, H_3]
    down_cols = W_down.to(DEVICE).float()[:, func_idx].T.contiguous()   # [N_func, H_3]

    # Build fingerprints in chunks (avoid OOM)
    CHUNK = 256
    N_func = gate_rows.shape[0]
    gate_31b_fps = torch.zeros(N_func, H_e, device=DEVICE)
    down_31b_fps = torch.zeros(N_func, H_e, device=DEVICE)
    for s in range(0, N_func, CHUNK):
        e = min(s + CHUNK, N_func)
        # Project to 31B vocab logits
        g_logits = gate_rows[s:e] @ embed_31b_T    # [chunk, V]
        d_logits = down_cols[s:e] @ embed_31b_T
        # Top-K
        g_vals, g_ids = g_logits.topk(K, dim=1)
        d_vals, d_ids = d_logits.topk(K, dim=1)
        # softmax weights
        g_w = torch.softmax(g_vals, dim=1)         # [chunk, K]
        d_w = torch.softmax(d_vals, dim=1)
        # Lookup in E2B embed
        g_embs = embed_e2b[g_ids]                  # [chunk, K, H_e]
        d_embs = embed_e2b[d_ids]
        g_fp = (g_w.unsqueeze(-1) * g_embs).sum(1)
        d_fp = (d_w.unsqueeze(-1) * d_embs).sum(1)
        gate_31b_fps[s:e] = F.normalize(g_fp, dim=1)
        down_31b_fps[s:e] = F.normalize(d_fp, dim=1)
        del g_logits, d_logits

    # Cosine similarity to E2B
    gate_sim = gate_e2b_fps @ gate_31b_fps.T     # [540, N_func]
    down_sim = down_e2b_fps @ down_31b_fps.T
    total_sim = (gate_sim + down_sim) / 2

    # Top match per E2B
    top_vals, top_idx = total_sim.topk(TOP_MATCHES, dim=1)
    for i in range(N_E2B):
        for k in range(TOP_MATCHES):
            j = top_idx[i, k].item()
            sim_total = top_vals[i, k].item()
            gs = gate_sim[i, j].item()
            ds = down_sim[i, j].item()
            row = rows[j]
            matches[i].append({
                "sim_total": sim_total, "gate_sim": gs, "down_sim": ds,
                "layer": L, "neuron": row["neuron"],
                "class": row["class"], "fg": row["fg"], "fd": row["fd"], "dn": row["dn"],
            })

    del W_gate, W_down, gate_rows, down_cols, gate_31b_fps, down_31b_fps, gate_sim, down_sim
    torch.cuda.empty_cache()

    elapsed = time.time() - t_start
    print(f"    L{L:>2}  {n_neurons_layer:>5d} neurons  elapsed={elapsed:.1f}s")

# Sort each E2B's matches by sim_total, keep top-TOP_MATCHES
print(f"\n[4] Sort matches and pick global top-{TOP_MATCHES} per E2B neuron...", flush=True)
final_matches = []
for i, r in enumerate(e2b_rows):
    matches[i].sort(key=lambda x: -x["sim_total"])
    final_matches.append({
        "e2b_id": r["id"],
        "e2b_layer": r["layer"],
        "e2b_neuron": r["neuron"],
        "e2b_function": r["annotation"].get("function_summary", "?"),
        "e2b_category": r["annotation"].get("function_category", "?"),
        "e2b_gate_top": [t["tok"] for t in r["gate_top_push"][:8]],
        "e2b_down_top": [t["tok"] for t in r["down_top_push"][:8]],
        "top_matches": matches[i][:TOP_MATCHES],
    })


# ─── Save & report ───────────────────────────────────────────
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "n_e2b": N_E2B,
        "top_matches_per_neuron": TOP_MATCHES,
        "K_topk": K,
        "matches": final_matches,
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")


# ─── Summary statistics ──────────────────────────────────────
print(f"\n{'='*100}")
print(f"  Top-match similarity distribution (best match per E2B neuron)")
print(f"{'='*100}")
best_sims = [m["top_matches"][0]["sim_total"] for m in final_matches]
best_sims.sort(reverse=True)

# Percentiles
import statistics
print(f"  N={len(best_sims)}")
print(f"  min  : {min(best_sims):.4f}")
print(f"  P10  : {best_sims[int(0.9*len(best_sims))]:.4f}")
print(f"  P25  : {best_sims[int(0.75*len(best_sims))]:.4f}")
print(f"  P50  : {best_sims[len(best_sims)//2]:.4f}")
print(f"  P75  : {best_sims[len(best_sims)//4]:.4f}")
print(f"  P90  : {best_sims[len(best_sims)//10]:.4f}")
print(f"  P99  : {best_sims[len(best_sims)//100]:.4f}")
print(f"  max  : {max(best_sims):.4f}")

# Show top-30 strongest matches
print(f"\n  Top-30 strongest matches (by best sim):")
sorted_matches = sorted(final_matches, key=lambda m: -m["top_matches"][0]["sim_total"])
for m in sorted_matches[:30]:
    bm = m["top_matches"][0]
    print(f"  E2B {m['e2b_id']:>10s} ({m['e2b_function'][:40]:<40s})")
    print(f"     → 31B L{bm['layer']:>2}#{bm['neuron']:<5d}  sim={bm['sim_total']:.3f}  (g={bm['gate_sim']:.3f}, d={bm['down_sim']:.3f})  [{bm['class']}]")

# Show bottom-10 (no good match)
print(f"\n  Bottom-10 (worst best match):")
for m in sorted_matches[-10:]:
    bm = m["top_matches"][0]
    print(f"  E2B {m['e2b_id']:>10s} ({m['e2b_function'][:40]:<40s})  →  31B L{bm['layer']:>2}#{bm['neuron']}  sim={bm['sim_total']:.3f}")

conn.close()
print("\n[Done]")
