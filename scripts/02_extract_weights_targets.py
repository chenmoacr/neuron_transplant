"""02_extract_weights_targets.py — 抽 31B 神经元 weights + 算 E2B 空间的 mimic targets

每个候选神经元 j (来自 31B layer L_j):
  1. 从 31B safetensors 抽:
       g_j  = W_gate_31b[L_j, j, :]   ∈ R^5376  (gate row)
       u_j  = W_up_31b[L_j, j, :]     ∈ R^5376  (up row)
       d_j  = W_down_31b[L_j, :, j]   ∈ R^5376  (down column)
  2. 用 31B embed_tokens 投影到 vocab (Gemma 4 E2B 和 31B 共享 vocab):
       gate_logits_j = g_j @ embed_31b.T            ∈ R^V
       down_logits_j = d_j @ embed_31b.T            ∈ R^V
  3. 取 top-K vocab tokens (用 logit weighted) + 用 E2B 自己的 embed 把这些 token 还原成 1536 维:
       gate_target_j ∈ R^1536  = weighted avg of E2B embed[top-K tokens of g_j]
       down_target_j ∈ R^1536  = weighted avg of E2B embed[top-K tokens of d_j]
  4. 训练时让 AmrCellM 的 W_gate_new[j]/W_down_new[:,j] 跟这两个 target 对齐

输出:
  outputs/mimic_targets.pt
    candidates: list[dict] (16 个)
    gate_targets: tensor [16, 1536]
    down_targets: tensor [16, 1536]
    up_targets:   tensor [16, 1536]  (上行也保存,for completeness)
    gate_top_tokens: list[list[(token_id, decoded_str, logit)]] for inspection
    down_top_tokens: list[list[(token_id, decoded_str, logit)]] for inspection
"""
import os, sys, json, struct
sys.stdout.reconfigure(encoding="utf-8")
import torch

CAND_JSON = r"J:\amr\neuron_transplant\outputs\candidates_16.json"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
OUT_PT    = r"J:\amr\neuron_transplant\outputs\mimic_targets.pt"
OUT_JSON  = r"J:\amr\neuron_transplant\outputs\mimic_targets_inspect.json"

DEVICE = "cuda:0"
TOP_K = 50   # 取 top-50 token,加权平均

# ─── 读 31B weight 的工具 (raw safetensors) ────────────────────
INDEX_JSON = os.path.join(MODEL_31B, "model.safetensors.index.json")
with open(INDEX_JSON, "r", encoding="utf-8") as f:
    index_31b = json.load(f)
weight_map_31b = index_31b["weight_map"]

DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
shard_cache = {}
def get_shard_header(shard_name, model_dir):
    key = (model_dir, shard_name)
    if key not in shard_cache:
        path = os.path.join(model_dir, shard_name)
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        hdr.pop("__metadata__", None)
        shard_cache[key] = (hdr, hlen, path)
    return shard_cache[key]

def raw_read_31b(tensor_key):
    shard_name = weight_map_31b[tensor_key]
    hdr, hlen, path = get_shard_header(shard_name, MODEL_31B)
    meta = hdr[tensor_key]
    start = 8 + hlen + meta["data_offsets"][0]
    size  = meta["data_offsets"][1] - meta["data_offsets"][0]
    with open(path, "rb") as f:
        f.seek(start); raw = f.read(size)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[meta["dtype"]]).reshape(meta["shape"])


# ─── 读 E2B embed (E2B 是单 safetensors) ──────────────────────
print("[1] Load E2B embed_tokens...", flush=True)
E2B_SAFETENSORS = os.path.join(MODEL_E2B, "model.safetensors")
with open(E2B_SAFETENSORS, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr_e2b = json.loads(f.read(hlen).decode("utf-8"))
    hdr_e2b.pop("__metadata__", None)

def raw_read_e2b(tensor_key):
    meta = hdr_e2b[tensor_key]
    start = 8 + hlen + meta["data_offsets"][0]
    size  = meta["data_offsets"][1] - meta["data_offsets"][0]
    with open(E2B_SAFETENSORS, "rb") as f:
        f.seek(start); raw = f.read(size)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[meta["dtype"]]).reshape(meta["shape"])

embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
print(f"    embed_e2b shape={tuple(embed_e2b.shape)}, dtype={embed_e2b.dtype}")
V_e2b, H_e2b = embed_e2b.shape

print("\n[2] Load 31B embed_tokens (for projecting 31B neurons to vocab)...", flush=True)
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
print(f"    embed_31b shape={tuple(embed_31b.shape)}")
V_31b, H_31b = embed_31b.shape
assert V_e2b == V_31b, f"vocab size mismatch: E2B={V_e2b}, 31B={V_31b}"
print(f"    vocab consistent: V={V_e2b}")


# ─── Load candidates ───────────────────────────────────────────
with open(CAND_JSON, "r", encoding="utf-8") as f:
    cand_data = json.load(f)
candidates = cand_data["candidates"]
print(f"\n[3] {len(candidates)} candidates loaded")


# ─── tokenizer (for printing inspect tokens) ────────────────────
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)


# ─── 对每个候选: 抽 31B weight, 投到 vocab, 算 E2B 空间 target ──
print(f"\n[4] Extract weights and compute mimic targets (top-K={TOP_K})...\n")
N = len(candidates)
gate_targets = torch.zeros(N, H_e2b)
down_targets = torch.zeros(N, H_e2b)
up_targets   = torch.zeros(N, H_e2b)
gate_top_records = []
down_top_records = []

for c in candidates:
    L = c["layer"]; n = c["neuron"]; idx = c["idx"]
    g_31b = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()[n]    # [H_31b]
    u_31b = raw_read_31b(f"model.language_model.layers.{L}.mlp.up_proj.weight").to(DEVICE).float()[n]
    d_31b = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()[:, n]
    # 投到 31B vocab
    g_logits = g_31b @ embed_31b.T   # [V]
    d_logits = d_31b @ embed_31b.T
    u_logits = u_31b @ embed_31b.T

    def topk_to_e2b(logits, K):
        v, i = logits.topk(K)
        # 把 logits 当 weight, softmax 归一
        w = torch.softmax(v, dim=0)  # [K]
        # 用 E2B embed 还原
        e = embed_e2b[i]              # [K, H_e2b]
        tgt = (w.unsqueeze(1) * e).sum(0)   # [H_e2b]
        return tgt, v.tolist(), i.tolist()

    gt, g_v, g_i = topk_to_e2b(g_logits, TOP_K)
    dt, d_v, d_i = topk_to_e2b(d_logits, TOP_K)
    ut, u_v, u_i = topk_to_e2b(u_logits, TOP_K)
    gate_targets[idx] = gt.cpu()
    down_targets[idx] = dt.cpu()
    up_targets[idx]   = ut.cpu()

    g_tokens = [(int(tid), tok.decode([tid]), float(lg)) for tid, lg in zip(g_i[:15], g_v[:15])]
    d_tokens = [(int(tid), tok.decode([tid]), float(lg)) for tid, lg in zip(d_i[:15], d_v[:15])]
    gate_top_records.append(g_tokens)
    down_top_records.append(d_tokens)

    print(f"  [{idx:>2}] {c['id']:>10s}  ||g_tgt||={gt.norm():.3f} ||d_tgt||={dt.norm():.3f}")
    print(f"       GATE top: {' | '.join(repr(t[1]) for t in g_tokens[:8])}")
    print(f"       DOWN top: {' | '.join(repr(t[1]) for t in d_tokens[:8])}")
    del g_31b, u_31b, d_31b, g_logits, d_logits, u_logits
    torch.cuda.empty_cache()


# ─── Save ──────────────────────────────────────────────────────
print(f"\n[5] Save...")
torch.save({
    "candidates": candidates,
    "gate_targets": gate_targets,
    "down_targets": down_targets,
    "up_targets":   up_targets,
    "top_k": TOP_K,
}, OUT_PT)
print(f"    {OUT_PT}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "n": N, "top_k": TOP_K,
        "candidates": candidates,
        "gate_top_tokens": gate_top_records,
        "down_top_tokens": down_top_records,
    }, f, ensure_ascii=False, indent=2)
print(f"    {OUT_JSON}")
print("[Done]")
