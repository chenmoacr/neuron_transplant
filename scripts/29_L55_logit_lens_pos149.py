"""29_L55_logit_lens_pos149.py — 在 code_lc_gemini 的 L55 pos 149 做 logit lens

L55 pos 149 是 L55#1889 神经元爆发位置 (A=-7 vs B=+159)。
看 path A 和 path B 在这个位置的 hidden_state 投影到 vocab 后,top-5 是什么 token,
理解这个位置发生了什么 (上下文 + 模型在想啥)。

也看 input_ids[149] 周围,看 prompt 那个位置的具体 token。
"""
import os, sys, json, struct
sys.stdout.reconfigure(encoding="utf-8")
import torch

CHAIN_PT = r"J:\amr\neuron_transplant\outputs\chain_code_lc_gemini.pt"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
LAYER = 55
POSITIONS = [147, 148, 149, 150, 151]
TOP_K = 8

print(f"[1] Load chain...", flush=True)
d = torch.load(CHAIN_PT, map_location="cpu", weights_only=False)

# 检查 token 上下文
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_31B, trust_remote_code=True)

A_ids = d["path_A"]["input_ids"]
B_ids = d["path_B"]["input_ids"]
print(f"  A_seq={len(A_ids)}, B_seq={len(B_ids)}")

print(f"\n[2] Tokens around pos 149:")
for path_name, ids in [("A", A_ids), ("B", B_ids)]:
    print(f"  path {path_name}:")
    for p in POSITIONS:
        if p >= len(ids): continue
        tk = tok.decode([ids[p]])
        ctx = tok.decode(ids[max(0,p-3):p+4])
        print(f"    pos {p:>3d} (id={ids[p]:>6d}): tok={tk!r}  context={ctx!r}")


# Raw read 31B embed (5376 x 262144)
print(f"\n[3] Raw read 31B embed for logit lens...", flush=True)
DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
idx_path = os.path.join(MODEL_31B, "model.safetensors.index.json")
weight_map = json.load(open(idx_path))["weight_map"]
key = "model.language_model.embed_tokens.weight"
shard_name = weight_map[key]
shard_path = os.path.join(MODEL_31B, shard_name)
with open(shard_path, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hlen).decode("utf-8")); hdr.pop("__metadata__", None)
m = hdr[key]
s = 8 + hlen + m["data_offsets"][0]
sz = m["data_offsets"][1] - m["data_offsets"][0]
with open(shard_path, "rb") as f:
    f.seek(s); raw = f.read(sz)
embed = torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[m["dtype"]]).reshape(m["shape"]).float()
print(f"  embed shape: {tuple(embed.shape)}")
embed_T = embed.T.contiguous()


# hidden_states: [61, seq, 5376], idx 0 = embed output, idx 1..60 = layers 0..59
# L55 → idx 56
print(f"\n[4] Logit lens at L{LAYER} (hidden_states[{LAYER+1}]) for path A & B, positions {POSITIONS}:")
for path_name in ["A", "B"]:
    hs = d[f"path_{path_name}"]["hidden_states"][LAYER + 1].float()   # [seq, 5376]
    print(f"\n  === Path {path_name} ===")
    for p in POSITIONS:
        if p >= hs.shape[0]:
            print(f"  pos {p}: out of range"); continue
        h = hs[p]   # [5376]
        logits = h @ embed_T   # [262144]
        top = logits.topk(TOP_K)
        toks = [tok.decode([i.item()]) for i in top.indices]
        toks_str = " | ".join(f"{t!r}({v:.1f})" for t,v in zip(toks, top.values))
        print(f"  pos {p:>3d}: {toks_str}")


# 同时看 L55#1889 神经元在 pos 145-155 的激活轨迹
print(f"\n[5] L{LAYER}#1889 activation trace at pos 140-155 (A vs B):")
A_mlp = d["path_A"]["mlp_intermediate"][LAYER].float()   # [635, 21504]
B_mlp = d["path_B"]["mlp_intermediate"][LAYER].float()
print(f"  {'pos':>3s}  {'A':>8s}  {'B':>8s}  {'diff':>8s}")
for p in range(140, 156):
    a = A_mlp[p, 1889].item()
    b = B_mlp[p, 1889].item()
    print(f"  {p:>3d}  {a:>+8.2f}  {b:>+8.2f}  {b-a:>+8.2f}")

print("\n[Done]")
