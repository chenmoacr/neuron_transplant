"""server_16_dump_top_specs.py — 对 QA diff 找出的 top 50 B-unique 神经元,
dump 它们在 31B 自己 vocab 上的 gate/up/down top tokens.

(模型还在 GPU 上时跑最快,但这次为了 reproducibility 重新加载)
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding="utf-8")

import torch
from transformers import AutoTokenizer

MODEL_PATH = "/root/autodl-tmp/gemma-4-31B-it"
QA_DIFF_JSON = "/root/autodl-tmp/qa_diff_31b_GB01.json"
OUT_JSON = "/root/autodl-tmp/top50_specs.json"
K = 15


import struct
DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
with open(os.path.join(MODEL_PATH, "model.safetensors.index.json"), "r") as f:
    weight_map = json.load(f)["weight_map"]
shard_cache = {}
def raw_read(key):
    sn = weight_map[key]
    if sn not in shard_cache:
        p = os.path.join(MODEL_PATH, sn)
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8")); hdr.pop("__metadata__", None)
        shard_cache[sn] = (hdr, hlen, p)
    hdr, hlen, p = shard_cache[sn]; m = hdr[key]
    s = 8 + hlen + m["data_offsets"][0]
    sz = m["data_offsets"][1] - m["data_offsets"][0]
    with open(p, "rb") as f:
        f.seek(s); raw = f.read(sz)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[m["dtype"]]).reshape(m["shape"])


print("Load tokenizer + embed (CPU)...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
embed = raw_read("model.language_model.embed_tokens.weight").float()
embed_T = embed.T.contiguous()
print(f"  embed: {embed.shape}", flush=True)

qa = json.load(open(QA_DIFF_JSON))
top_B = qa["top_B_neurons"]
top_A = qa["top_A_neurons"]
print(f"  top_B: {len(top_B)}, top_A: {len(top_A)}", flush=True)


def topk_tokens(vec, K, largest=True):
    logits = vec @ embed_T   # CPU operation
    v, i = logits.topk(K, largest=largest)
    return [{"id": int(idx.item()), "tok": tok.decode([idx.item()]), "logit": float(val.item())}
            for val, idx in zip(v, i)]


def dump_neuron(layer, neuron):
    g = raw_read(f"model.language_model.layers.{layer}.mlp.gate_proj.weight").float()[neuron]
    u = raw_read(f"model.language_model.layers.{layer}.mlp.up_proj.weight").float()[neuron]
    d = raw_read(f"model.language_model.layers.{layer}.mlp.down_proj.weight").float()[:, neuron]
    return {
        "gate_top": topk_tokens(g, K, True),
        "gate_bot": topk_tokens(g, K, False),
        "up_top":   topk_tokens(u, K, True),
        "down_top": topk_tokens(d, K, True),
        "down_bot": topk_tokens(d, K, False),
        "g_norm": float(g.norm()),
        "u_norm": float(u.norm()),
        "d_norm": float(d.norm()),
    }


print("\n=== Dumping top 50 B-unique neurons ===", flush=True)
B_specs = []
for r, n in enumerate(top_B):
    L, ni, diff = n["layer"], n["neuron"], n["diff"]
    spec = dump_neuron(L, ni)
    B_specs.append({"rank": r+1, "layer": L, "neuron": ni, "diff": diff,
                    "score_B": n["score_B"], "score_A": n["score_A"], **spec})
    if r < 20:
        gtop = " | ".join(repr(t["tok"]) for t in spec["gate_top"][:8])
        dtop = " | ".join(repr(t["tok"]) for t in spec["down_top"][:8])
        print(f"\n[{r+1}] L{L}#{ni}  diff={diff:+.2f}  (B={n['score_B']:.2f}, A={n['score_A']:.2f})")
        print(f"    GATE: {gtop}")
        print(f"    DOWN: {dtop}")

print("\n=== Dumping top 50 A-unique neurons ===", flush=True)
A_specs = []
for r, n in enumerate(top_A):
    L, ni, diff = n["layer"], n["neuron"], n["diff"]
    spec = dump_neuron(L, ni)
    A_specs.append({"rank": r+1, "layer": L, "neuron": ni, "diff": diff,
                    "score_B": n["score_B"], "score_A": n["score_A"], **spec})
    if r < 20:
        gtop = " | ".join(repr(t["tok"]) for t in spec["gate_top"][:8])
        dtop = " | ".join(repr(t["tok"]) for t in spec["down_top"][:8])
        print(f"\n[{r+1}] L{L}#{ni}  diff={diff:+.2f}")
        print(f"    GATE: {gtop}")
        print(f"    DOWN: {dtop}")

with open(OUT_JSON, "w") as f:
    json.dump({"top_B_specs": B_specs, "top_A_specs": A_specs}, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")
