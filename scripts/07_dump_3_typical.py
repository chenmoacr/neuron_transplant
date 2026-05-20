"""07_dump_3_typical.py — 抽 3 个 31B 典型功能神经元的完整 deep dive

候选 (来自之前 16 个里 down 端也清晰的):
  L47#2809   Australia → Winter   (地理→季节映射)
  L50#6901   Humanities → Social  (学科→属性)
  L50#496    Subscription → Season (订阅→季)

对每个 dump:
  - gate row: top-15 push + top-15 suppress (vocab logit lens)
  - up   row: top-10 push (gate 的乘数门)
  - down col: top-15 push + top-15 suppress
  - 一些数值: ||g||, ||u||, ||d||, gate-down 余弦, gate-up 余弦
"""
import os, sys, json, struct
sys.stdout.reconfigure(encoding="utf-8")
import torch

MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
OUT = r"J:\amr\neuron_transplant\outputs\three_typical_neurons.json"
DEVICE = "cuda:0"

TARGETS = [
    (47, 2809,  "Australia → Winter (geo→season)"),
    (50, 6901,  "Humanities → Social (academia→property)"),
    (50, 496,   "Subscription → Season (commerce→time)"),
]
K = 20


# raw read for 31B
DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
with open(os.path.join(MODEL_31B, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
    weight_map = json.load(f)["weight_map"]
shard_cache = {}
def raw_read(key):
    sn = weight_map[key]
    if sn not in shard_cache:
        p = os.path.join(MODEL_31B, sn)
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


print("[1] Load 31B embed and tokenizer...", flush=True)
embed_31b = raw_read("model.language_model.embed_tokens.weight").to(DEVICE).float()
print(f"    embed_31b: {tuple(embed_31b.shape)}")
embed_31b_T = embed_31b.T.contiguous()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)


def project(vec):
    """vec ∈ R^H → vocab logits"""
    return (vec @ embed_31b_T).cpu()

def topk_with_tokens(logits, K, largest=True):
    v, i = logits.topk(K, largest=largest)
    return [(int(idx.item()), tok.decode([idx.item()]), float(val.item()))
            for val, idx in zip(v, i)]


records = []
for L, n, hint in TARGETS:
    print(f"\n{'='*100}")
    print(f"  31B L{L}#{n}  ({hint})")
    print(f"{'='*100}")
    g_row = raw_read(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()[n]
    u_row = raw_read(f"model.language_model.layers.{L}.mlp.up_proj.weight").to(DEVICE).float()[n]
    d_col = raw_read(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()[:, n]

    g_norm = g_row.norm().item()
    u_norm = u_row.norm().item()
    d_norm = d_col.norm().item()
    cos_g_d = torch.nn.functional.cosine_similarity(g_row.unsqueeze(0), d_col.unsqueeze(0)).item()
    cos_g_u = torch.nn.functional.cosine_similarity(g_row.unsqueeze(0), u_row.unsqueeze(0)).item()
    cos_u_d = torch.nn.functional.cosine_similarity(u_row.unsqueeze(0), d_col.unsqueeze(0)).item()

    g_logits = project(g_row)
    u_logits = project(u_row)
    d_logits = project(d_col)

    g_top   = topk_with_tokens(g_logits, K, largest=True)
    g_bot   = topk_with_tokens(g_logits, K, largest=False)
    u_top   = topk_with_tokens(u_logits, K, largest=True)
    d_top   = topk_with_tokens(d_logits, K, largest=True)
    d_bot   = topk_with_tokens(d_logits, K, largest=False)

    print(f"\n  Norms: ||g||={g_norm:.3f}  ||u||={u_norm:.3f}  ||d||={d_norm:.3f}")
    print(f"  Direction cosines:  cos(g,d)={cos_g_d:+.4f}  cos(g,u)={cos_g_u:+.4f}  cos(u,d)={cos_u_d:+.4f}")

    print(f"\n  GATE top-{K} push (token push 神经元激活的方向):")
    for r, (tid, t, lg) in enumerate(g_top):
        print(f"    {r+1:>2}.  {t!r:30s}  +{lg:.3f}")
    print(f"\n  GATE top-{K} suppress (input 出现这些 token 时神经元被抑制):")
    for r, (tid, t, lg) in enumerate(g_bot):
        print(f"    {r+1:>2}.  {t!r:30s}  {lg:.3f}")

    print(f"\n  UP top-{K} push (乘数门方向; 跟 gate 一起决定是否激活):")
    for r, (tid, t, lg) in enumerate(u_top):
        print(f"    {r+1:>2}.  {t!r:30s}  +{lg:.3f}")

    print(f"\n  DOWN top-{K} push (激活后写入残差流, 让 vocab 上这些 token logit 上升):")
    for r, (tid, t, lg) in enumerate(d_top):
        print(f"    {r+1:>2}.  {t!r:30s}  +{lg:.3f}")
    print(f"\n  DOWN top-{K} suppress (激活后让 vocab 上这些 token logit 下降):")
    for r, (tid, t, lg) in enumerate(d_bot):
        print(f"    {r+1:>2}.  {t!r:30s}  {lg:.3f}")

    records.append({
        "layer": L, "neuron": n, "hint": hint,
        "g_norm": g_norm, "u_norm": u_norm, "d_norm": d_norm,
        "cos_gate_down": cos_g_d, "cos_gate_up": cos_g_u, "cos_up_down": cos_u_d,
        "gate_top_push":     [{"id":x[0],"tok":x[1],"logit":x[2]} for x in g_top],
        "gate_top_suppress": [{"id":x[0],"tok":x[1],"logit":x[2]} for x in g_bot],
        "up_top_push":       [{"id":x[0],"tok":x[1],"logit":x[2]} for x in u_top],
        "down_top_push":     [{"id":x[0],"tok":x[1],"logit":x[2]} for x in d_top],
        "down_top_suppress": [{"id":x[0],"tok":x[1],"logit":x[2]} for x in d_bot],
    })

    del g_row, u_row, d_col
    torch.cuda.empty_cache()


with open(OUT, "w", encoding="utf-8") as f:
    json.dump({"K": K, "neurons": records}, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT}")
