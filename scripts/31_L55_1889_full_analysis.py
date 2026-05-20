"""31_L55_1889_full_analysis.py — L55#1889 完整解剖

(A) 激活条件:
    扫 code_lc_gemini + thought_synth_html 两个 chain 的 path A/B
    找所有 |act| > 20 的位置,decode 该 token + 上下文,看共同模式

(B) 残差流写入方向:
    raw read 31B W_down[55][:, 1889] (维度 [5376])
    乘上一个标量激活值 → 真实写入的残差向量
    投到 31B embed.T 看 push 的 top-K vocab token (logit lens of write direction)
    再投到 E2B embed.T 看 vocab token (跨模型语义看是否一致)
"""
import os, sys, json, struct, torch
sys.stdout.reconfigure(encoding="utf-8")

MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"

CHAINS = {
    "code_lc_gemini":     r"J:\amr\neuron_transplant\outputs\chain_code_lc_gemini.pt",
    "thought_synth_html": r"J:\amr\neuron_transplant\outputs\chain_thought_synth_html.pt",
}

LAYER = 55
NEURON = 1889
ACT_THRESHOLD = 15.0   # 报告所有 |act|>15 的位置
TOP_K_VOCAB = 15

# ─── safetensors raw read ────────────────────────────────
DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

def raw_read(model_path, key):
    idx = json.load(open(os.path.join(model_path, "model.safetensors.index.json"))) if \
          os.path.exists(os.path.join(model_path, "model.safetensors.index.json")) else None
    if idx:
        shard = idx["weight_map"][key]
        path = os.path.join(model_path, shard)
    else:
        path = os.path.join(model_path, "model.safetensors")
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8")); hdr.pop("__metadata__", None)
    m = hdr[key]
    s = 8 + hlen + m["data_offsets"][0]
    sz = m["data_offsets"][1] - m["data_offsets"][0]
    with open(path, "rb") as f:
        f.seek(s); raw = f.read(sz)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[m["dtype"]]).reshape(m["shape"])

# ─── tokenizer for context decoding ─────────────────────
from transformers import AutoTokenizer
tok_31b = AutoTokenizer.from_pretrained(MODEL_31B, trust_remote_code=True)


# ─── (A) Activation condition scan ──────────────────────
print(f"="*80)
print(f"  PART A: 激活条件扫描 — L{LAYER}#{NEURON}")
print(f"="*80)
all_fires = []   # list of (qa, path, pos, act, token, context_text)
for qa, path in CHAINS.items():
    print(f"\n[{qa}] loading...", flush=True)
    d = torch.load(path, map_location="cpu", weights_only=False)
    for path_name in ["A", "B"]:
        ids = d[f"path_{path_name}"]["input_ids"]
        acts = d[f"path_{path_name}"]["mlp_intermediate"][LAYER, :, NEURON].float()
        # find all positions where |act| > threshold
        strong_mask = acts.abs() > ACT_THRESHOLD
        positions = strong_mask.nonzero().flatten().tolist()
        print(f"  path {path_name}: |act|>{ACT_THRESHOLD} count = {len(positions)}")
        for pos in positions:
            tk = tok_31b.decode([ids[pos]])
            ctx_left = tok_31b.decode(ids[max(0,pos-8):pos])
            ctx_right = tok_31b.decode(ids[pos+1:min(len(ids), pos+5)])
            all_fires.append({
                "qa": qa, "path": path_name, "pos": pos,
                "act": acts[pos].item(),
                "token": tk,
                "context_left": ctx_left,
                "context_right": ctx_right,
            })

# 按激活强度排序
all_fires.sort(key=lambda r: abs(r["act"]), reverse=True)
print(f"\n=== Top {min(40, len(all_fires))} strongest activations (sorted by |act|) ===")
print(f"  {'QA':<20s} {'P':>1s} {'pos':>4s} {'act':>8s}  ctx_left → [token] ← ctx_right")
for r in all_fires[:40]:
    print(f"  {r['qa']:<20s} {r['path']:>1s} {r['pos']:>4d} {r['act']:>+8.2f}  "
          f"{r['context_left']!r} → [{r['token']!r}] ← {r['context_right']!r}")


# ─── (B) Residual write direction analysis ──────────────
print(f"\n\n{'='*80}")
print(f"  PART B: 残差流写入方向 — W_down[{LAYER}][:, {NEURON}]")
print(f"{'='*80}")
W_down = raw_read(MODEL_31B, f"model.language_model.layers.{LAYER}.mlp.down_proj.weight").float()
print(f"\nW_down shape: {tuple(W_down.shape)}  (rows=hidden_out, cols=intermediate)")

write_vec = W_down[:, NEURON]  # [5376]
print(f"\nWrite vector (column {NEURON}): shape={tuple(write_vec.shape)}, norm={write_vec.norm().item():.3f}")

# Project to 31B vocab
print(f"\n[B.1] Logit lens of write direction onto 31B vocab:")
embed_31b = raw_read(MODEL_31B, "model.language_model.embed_tokens.weight").float()
logits_31b = embed_31b @ write_vec   # [vocab, hidden] @ [hidden] = [vocab]
top_pos = logits_31b.topk(TOP_K_VOCAB)
top_neg = logits_31b.topk(TOP_K_VOCAB, largest=False)
print(f"  Top {TOP_K_VOCAB} POSITIVE push (positive act → boost these tokens):")
for r in range(TOP_K_VOCAB):
    tid = top_pos.indices[r].item()
    print(f"    {r+1:>2d}. id={tid:>6d}  logit={top_pos.values[r]:>+7.2f}  tok={tok_31b.decode([tid])!r}")
print(f"\n  Top {TOP_K_VOCAB} NEGATIVE push (positive act → suppress these tokens):")
for r in range(TOP_K_VOCAB):
    tid = top_neg.indices[r].item()
    print(f"    {r+1:>2d}. id={tid:>6d}  logit={top_neg.values[r]:>+7.2f}  tok={tok_31b.decode([tid])!r}")
del embed_31b, logits_31b


# Project to E2B vocab (same Gemma 4 tokenizer = same vocab IDs)
print(f"\n[B.2] Project to E2B vocab (5376-dim → 1536-dim aren't compatible — 这只是个想象实验)")
print(f"      跳过: 31B 的 W_down 和 E2B 的 embed 维度不一致(5376 vs 1536),")
print(f"      只能通过 vocab top-K 桥接来对应 (AmrCellMix 已经做了)")


# ─── (C) E2B vocab token analysis using top-K from 31B side ─
print(f"\n[B.3] 31B vocab top-K tokens → E2B vocab same IDs:")
tok_e2b = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
print(f"  (Gemma 4 系列 tokenizer 共享 vocab,id 直接复用)")
print(f"\n  POSITIVE push tokens (前 15):")
for r in range(TOP_K_VOCAB):
    tid = top_pos.indices[r].item()
    e2b_tok = tok_e2b.decode([tid])
    print(f"    id={tid:>6d}  E2B-tok={e2b_tok!r}")

# Save
with open(r"J:\amr\neuron_transplant\outputs\L55_1889_decoded.json", "w", encoding="utf-8") as f:
    json.dump({
        "layer": LAYER, "neuron": NEURON,
        "activation_threshold": ACT_THRESHOLD,
        "all_strong_fires_count": len(all_fires),
        "top_40_strongest_fires": all_fires[:40],
        "write_vector_norm": write_vec.norm().item(),
        "top_positive_push_tokens": [
            {"id": int(top_pos.indices[r]), "logit": float(top_pos.values[r]),
             "tok_31b": tok_31b.decode([top_pos.indices[r].item()])}
            for r in range(TOP_K_VOCAB)],
        "top_negative_push_tokens": [
            {"id": int(top_neg.indices[r]), "logit": float(top_neg.values[r]),
             "tok_31b": tok_31b.decode([top_neg.indices[r].item()])}
            for r in range(TOP_K_VOCAB)],
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] J:\\amr\\neuron_transplant\\outputs\\L55_1889_decoded.json")
