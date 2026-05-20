"""11_what_is_cuneiform.py — 楔形文字 token 在 31B 内部到底是做什么的

3 个检测:
  A. 31B embed 上 cuneiform token row norm 的分布 vs 普通 token
     → 如果 norm 大幅低 → 几乎未训练 (近随机 init)
     → 如果 norm 接近 → 被训练过但非主流方向
     → 如果 norm 高 → 有显著语义角色

  B. 楔形 token 在 31B vocab 上跟其他 token 的余弦相似度分布
     → 看它们是否互相聚集 (形成"楔形子空间")
     → 跟自然语言 token 的距离

  C. 选 top-5 culprit 神经元, 看它们在 31B 自家 vocab 上的 gate/up/down spec
     → gate top: 这个神经元什么时候激活? (输入 X = ?)
     → down top: 激活时写什么? (Y = cuneiform? 还是别的?)
     → up top: 门控乘子
     → 一起回答: cuneiform 是 down 的真实主分量, 还是"次要副产物"
"""
import os, sys, json, struct
sys.stdout.reconfigure(encoding="utf-8")
import torch

MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
DEVICE = "cuda:0"
OUT = r"J:\amr\neuron_transplant\outputs\cuneiform_inspect.json"

# Top-5 culprit 神经元
TARGETS = [
    (22, 14336),
    (25, 19546),
    (20, 11518),
    (23, 18012),
    (25, 19444),
]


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


print("[1] Load 31B embed + tokenizer...", flush=True)
embed_31b = raw_read("model.language_model.embed_tokens.weight").to(DEVICE).float()
print(f"    31B embed: {tuple(embed_31b.shape)}")
embed_31b_T = embed_31b.T.contiguous()
V, H = embed_31b.shape

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)


# ─── A. cuneiform vs normal token row norm ─────────────────────
print(f"\n[A] Row norm distribution: cuneiform vs other tokens...", flush=True)
cuneiform_ids = []
clean_text_ids = []
for tid in range(V):
    s = tok.decode([tid], skip_special_tokens=False)
    if any(0x12000 <= ord(c) <= 0x123FF for c in s):
        cuneiform_ids.append(tid)
    elif s.strip() and not s.startswith("<unused") and all(0x20 <= ord(c) < 0x10000 for c in s):
        # 普通文本 token
        clean_text_ids.append(tid)

cuneiform_ids_t = torch.tensor(cuneiform_ids, device=DEVICE)
clean_ids_t = torch.tensor(clean_text_ids, device=DEVICE)

row_norms = embed_31b.norm(dim=1)   # [V]
cun_norms = row_norms[cuneiform_ids_t]
clean_norms = row_norms[clean_ids_t]
all_norms = row_norms

print(f"    n_cuneiform: {len(cuneiform_ids)}, n_clean_text: {len(clean_text_ids)}")
print(f"    norm stats (mean ± std,  min/median/max):")
print(f"      cuneiform:    {cun_norms.mean():.3f} ± {cun_norms.std():.3f},  "
      f"{cun_norms.min():.3f}/{cun_norms.median():.3f}/{cun_norms.max():.3f}")
print(f"      clean text:   {clean_norms.mean():.3f} ± {clean_norms.std():.3f},  "
      f"{clean_norms.min():.3f}/{clean_norms.median():.3f}/{clean_norms.max():.3f}")
print(f"      all vocab:    {all_norms.mean():.3f} ± {all_norms.std():.3f}")
norm_ratio = cun_norms.mean() / clean_norms.mean()
print(f"    cuneiform/clean ratio: {norm_ratio:.3f}")
if norm_ratio < 0.5:
    interp = "近随机 init, 几乎未训练"
elif norm_ratio < 0.9:
    interp = "训练过但权重小, 弱角色"
elif norm_ratio <= 1.1:
    interp = "正常训练强度, 跟普通 token 量级一致"
else:
    interp = "比普通 token 还强, 可能有特殊功能"
print(f"    interpretation: {interp}")


# ─── B. cuneiform 内部 + 跟普通 token 的余弦 ─────────────────────
print(f"\n[B] Cosine similarity: cuneiform ↔ cuneiform vs cuneiform ↔ clean...", flush=True)
# 抽样: cuneiform 内部 200 对, cuneiform-clean 200 对
import random
random.seed(0)
n_pairs = 200
emb_norm = embed_31b / embed_31b.norm(dim=1, keepdim=True).clamp_min(1e-9)

def avg_cos(ids_a, ids_b, n):
    sample_a = random.sample(ids_a, min(n, len(ids_a)))
    sample_b = random.sample(ids_b, min(n, len(ids_b)))
    a = emb_norm[torch.tensor(sample_a, device=DEVICE)]
    b = emb_norm[torch.tensor(sample_b, device=DEVICE)]
    cos = (a @ b.T)
    return cos.mean().item(), cos.std().item()

cun_to_cun_mean, cun_to_cun_std = avg_cos(cuneiform_ids, cuneiform_ids, n_pairs)
cun_to_clean_mean, cun_to_clean_std = avg_cos(cuneiform_ids, clean_text_ids, n_pairs)
clean_to_clean_mean, clean_to_clean_std = avg_cos(clean_text_ids, clean_text_ids, n_pairs)
print(f"    cuneiform ↔ cuneiform:  mean cos = {cun_to_cun_mean:+.4f} ± {cun_to_cun_std:.4f}")
print(f"    cuneiform ↔ clean text: mean cos = {cun_to_clean_mean:+.4f} ± {cun_to_clean_std:.4f}")
print(f"    clean ↔ clean baseline: mean cos = {clean_to_clean_mean:+.4f} ± {clean_to_clean_std:.4f}")


# ─── C. Top-5 culprit 神经元在 31B 自家 vocab 上的 spec ──────────
print(f"\n[C] Top-5 culprit neurons: their 31B-vocab gate/up/down top-15 push & suppress")
print("    (看 down 是否真的 cuneiform 主导, gate 是什么 trigger)\n")

def topk_31b(vec, K=15, largest=True):
    logits = vec @ embed_31b_T
    v, i = logits.topk(K, largest=largest)
    return [(int(idx.item()), tok.decode([idx.item()]), float(val.item()))
            for val, idx in zip(v, i)]

records = []
for L, n in TARGETS:
    print(f"\n  ─── 31B L{L}#{n} ───")
    g_row = raw_read(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()[n]
    u_row = raw_read(f"model.language_model.layers.{L}.mlp.up_proj.weight").to(DEVICE).float()[n]
    d_col = raw_read(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()[:, n]

    g_top = topk_31b(g_row, 15, True)
    g_bot = topk_31b(g_row, 15, False)
    u_top = topk_31b(u_row, 15, True)
    d_top = topk_31b(d_col, 15, True)
    d_bot = topk_31b(d_col, 15, False)

    # Is the top token cuneiform?
    n_cun_in_dtop = sum(1 for (_, t, _) in d_top if any(0x12000 <= ord(c) <= 0x123FF for c in t))

    print(f"    GATE top: {' | '.join(repr(x[1]) for x in g_top[:10])}")
    print(f"    UP   top: {' | '.join(repr(x[1]) for x in u_top[:10])}")
    print(f"    DOWN top: {' | '.join(repr(x[1]) for x in d_top[:10])}")
    print(f"    DOWN bot: {' | '.join(repr(x[1]) for x in d_bot[:10])}")
    print(f"    cuneiform in DOWN top-15: {n_cun_in_dtop}/15")

    records.append({
        "layer": L, "neuron": n,
        "gate_top": [{"id": x[0], "tok": x[1], "logit": x[2]} for x in g_top],
        "gate_suppress": [{"id": x[0], "tok": x[1], "logit": x[2]} for x in g_bot],
        "up_top": [{"id": x[0], "tok": x[1], "logit": x[2]} for x in u_top],
        "down_top": [{"id": x[0], "tok": x[1], "logit": x[2]} for x in d_top],
        "down_suppress": [{"id": x[0], "tok": x[1], "logit": x[2]} for x in d_bot],
        "cun_count_in_down_top15": n_cun_in_dtop,
    })

    del g_row, u_row, d_col
    torch.cuda.empty_cache()


with open(OUT, "w", encoding="utf-8") as f:
    json.dump({
        "norm_stats": {
            "cuneiform_mean": cun_norms.mean().item(),
            "cuneiform_std": cun_norms.std().item(),
            "clean_text_mean": clean_norms.mean().item(),
            "clean_text_std": clean_norms.std().item(),
            "all_vocab_mean": all_norms.mean().item(),
            "ratio": norm_ratio.item(),
            "interpretation": interp,
        },
        "cos_stats": {
            "cun_to_cun": cun_to_cun_mean,
            "cun_to_clean": cun_to_clean_mean,
            "clean_to_clean": clean_to_clean_mean,
        },
        "top5_culprit_neurons": records,
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT}")
