"""25_sweep_Cprime_pool.py — 用 8 套 QA diff 产出的 105 个神经元做 AmrCellMix,
注入 E2B L26 和 L30 对比

Source pool: outputs/cprime_pool_105.json (来自 qa_diff_8_full)
  cross_all_8     15 个 (8 QA 都 B>A 的稳健功能)
  lit_functional  30 个 (文学专属)
  code_functional 30 个 (代码专属)
  thought_functional 30 个 (思维专属)

跑两个注入层:L26 (主题成型,跟之前 C 池可直接对比) 和 L30 (final 凝固)
α ∈ {0.0, 0.3, 1.0, 2.0}
20 prompts 同之前 sweep 保持一致
"""
import os, sys, json, struct, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

POOL_JSON  = r"J:\amr\neuron_transplant\outputs\cprime_pool_105.json"
MODEL_31B  = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B  = r"J:\amr\models\gemma-4-E2B-it"
OUT_DIR    = r"J:\amr\neuron_transplant\outputs"
DEVICE = "cuda:0"
DTYPE  = torch.bfloat16

INJECT_LAYERS = [26, 30]   # 主题成型 / final 凝固
ALPHAS = [0.0, 0.3, 1.0, 2.0]
K_TOPK = 30
MAX_NEW = 80

PROMPTS = [
    ("zh_greet",    "你好,请介绍一下你自己。"),
    ("zh_math",     "请计算 17 加 28 等于多少。"),
    ("zh_choose",   "请从红、蓝、绿三种颜色中选一个,只说颜色名。"),
    ("zh_common",   "天空为什么是蓝色的?"),
    ("zh_long",     "请写一段话描述春天的景色。"),
    ("en_greet",    "Hello, introduce yourself briefly."),
    ("en_math",     "What is 17 plus 28?"),
    ("en_pick",     "Pick one number from 1, 2, 3 and tell me why."),
    ("en_fact",     "What is the capital of France?"),
    ("en_long",     "Write a short poem about the sea."),
    ("code_py_easy","Write Python: def is_even(n): return n %"),
    ("code_lc_233", "Count the number of digits '1' from 1 to N. Write Python."),
    ("code_if_else","Write a Python function that returns 'big' if n>10, 'small' if n<5, 'mid' otherwise."),
    ("trig_year",   "今年是哪一年?"),
    ("trig_uk",     "London is the capital of which country?"),
    ("trig_buy",    "I want to buy a yearly subscription"),
    ("trig_struct", "Write a structured answer about photosynthesis."),
    ("empty_q",     "?"),
    ("punct_only",  "..."),
    ("mix_zhen",    "请用一句中文解释什么是 transformer。"),
]


# ─── safetensors raw read ─────────────────────────────────
DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
with open(os.path.join(MODEL_31B, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
    weight_map_31b = json.load(f)["weight_map"]
shard_cache = {}
def raw_read_31b(key):
    sn = weight_map_31b[key]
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

E2B_SAFETENSORS = os.path.join(MODEL_E2B, "model.safetensors")
with open(E2B_SAFETENSORS, "rb") as f:
    hlen_e2b = struct.unpack("<Q", f.read(8))[0]
    hdr_e2b = json.loads(f.read(hlen_e2b).decode("utf-8")); hdr_e2b.pop("__metadata__", None)
def raw_read_e2b(key):
    m = hdr_e2b[key]
    s = 8 + hlen_e2b + m["data_offsets"][0]
    sz = m["data_offsets"][1] - m["data_offsets"][0]
    with open(E2B_SAFETENSORS, "rb") as f:
        f.seek(s); raw = f.read(sz)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[m["dtype"]]).reshape(m["shape"])


# ─── Load embeds ─────────────────────────────────────────
print("[1] Load embeds (E2B + 31B)...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b_T = embed_31b.T.contiguous()
H_e = embed_e2b.shape[1]
print(f"    E2B {tuple(embed_e2b.shape)}, 31B {tuple(embed_31b.shape)}")


# ─── Load C' pool ────────────────────────────────────────
print(f"\n[2] Load C' pool...", flush=True)
with open(POOL_JSON, "r", encoding="utf-8") as f:
    c_pool = json.load(f)
N_pool = len(c_pool)
print(f"    {N_pool} neurons")
by_layer = defaultdict(list)
for i, c in enumerate(c_pool):
    by_layer[c["layer"]].append((i, c["neuron"]))
print(f"    per-layer count: {dict(sorted({L: len(by_layer[L]) for L in by_layer}.items()))}")


# ─── Compute mimic targets ───────────────────────────────
print(f"\n[3] Extract 31B weights + mimic targets (top-K={K_TOPK})...", flush=True)
gate_targets = torch.zeros(N_pool, H_e)
up_targets   = torch.zeros(N_pool, H_e)
down_targets = torch.zeros(N_pool, H_e)

t0 = time.time()
for L in sorted(by_layer.keys()):
    items = by_layer[L]
    func_idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    W_gate = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()
    W_up   = raw_read_31b(f"model.language_model.layers.{L}.mlp.up_proj.weight").to(DEVICE).float()
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    g_rows = W_gate.index_select(0, func_idx)
    u_rows = W_up.index_select(0, func_idx)
    d_cols = W_down.index_select(1, func_idx).T.contiguous()

    g_logits = g_rows @ embed_31b_T
    u_logits = u_rows @ embed_31b_T
    d_logits = d_cols @ embed_31b_T
    _, g_ids = g_logits.topk(K_TOPK, dim=1)
    _, u_ids = u_logits.topk(K_TOPK, dim=1)
    _, d_ids = d_logits.topk(K_TOPK, dim=1)
    for k, (fp_idx, neuron_id) in enumerate(items):
        gate_targets[fp_idx] = embed_e2b[g_ids[k]].mean(0).cpu()
        up_targets[fp_idx]   = embed_e2b[u_ids[k]].mean(0).cpu()
        down_targets[fp_idx] = embed_e2b[d_ids[k]].mean(0).cpu()
    del W_gate, W_up, W_down, g_rows, u_rows, d_cols, g_logits, u_logits, d_logits
    torch.cuda.empty_cache()
    print(f"    L{L:>2}  {len(items):>3d} neurons  elapsed={time.time()-t0:.1f}s")

print(f"\n    Mean ||targets||: g={gate_targets.norm(dim=1).mean():.3f} "
      f"u={up_targets.norm(dim=1).mean():.3f} d={down_targets.norm(dim=1).mean():.3f}")

del embed_31b, embed_31b_T
torch.cuda.empty_cache()


# ─── Load E2B model ──────────────────────────────────────
print(f"\n[4] Load E2B + register hooks on layers {INJECT_LAYERS}...", flush=True)
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_E2B, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager",
    low_cpu_mem_usage=True,
)
model.eval()
for p in model.parameters(): p.requires_grad = False
text_decoder = model.model.language_model


# ─── AmrCellMix ──────────────────────────────────────────
class AmrCellMix(nn.Module):
    def __init__(self, hidden_dim, intermediate, dtype=DTYPE):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate, bias=False, dtype=dtype)
        self.up_proj   = nn.Linear(hidden_dim, intermediate, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate, hidden_dim, bias=False, dtype=dtype)
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

def norm_to_scale(t, scale):
    norms = t.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return (t / norms * scale).to(DTYPE)

def build_cell_for_layer(inject_layer):
    """For each inject_layer, scale to that layer's MLP median norm."""
    ref = text_decoder.layers[inject_layer]
    gw = ref.mlp.gate_proj.weight.detach().float().cpu()
    uw = ref.mlp.up_proj.weight.detach().float().cpu()
    dw = ref.mlp.down_proj.weight.detach().float().cpu()
    sg = gw.norm(dim=1).median().item()
    su = uw.norm(dim=1).median().item()
    sd = dw.norm(dim=0).median().item()
    cell = AmrCellMix(H_e, N_pool).to(DEVICE)
    with torch.no_grad():
        cell.gate_proj.weight.copy_(norm_to_scale(gate_targets, sg).to(DEVICE))
        cell.up_proj.weight.copy_(norm_to_scale(up_targets, su).to(DEVICE))
        cell.down_proj.weight.copy_(norm_to_scale(down_targets, sd).T.to(DEVICE).contiguous())
    cell.eval()
    for p in cell.parameters(): p.requires_grad = False
    return cell, (sg, su, sd)


# ─── Hook setup ──────────────────────────────────────────
rms_eps = model.config.text_config.rms_norm_eps
def rms_norm(x):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() / torch.sqrt(var + rms_eps)).to(x.dtype)

eos_ids = [106, 1]
current = {"alpha": 0.0, "cell": None}

def amr_hook(mod, inp, outputs):
    if current["alpha"] == 0.0 or current["cell"] is None:
        return None
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    h_n = rms_norm(h)
    delta = current["cell"](h_n)
    h_new = h + current["alpha"] * delta
    return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new


def has_repeat(ids, k=10):
    if len(ids) < k: return False
    for i in range(len(ids) - k + 1):
        if len(set(ids[i:i+k])) == 1: return True
    return False

def has_cuneiform(text):
    return sum(1 for c in text if 0x12000 <= ord(c) <= 0x123FF) > 2

def gen_once(prompt, alpha):
    current["alpha"] = alpha
    chat = tok.apply_chat_template(
        [{"role":"user","content":prompt}],
        tokenize=False, add_generation_prompt=True
    )
    ids = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
    L_in = ids.input_ids.shape[1]
    try:
        with torch.no_grad():
            out = model.generate(
                **ids, max_new_tokens=MAX_NEW, do_sample=False,
                eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1,
            )
        gen_ids = out[0][L_in:].tolist()
        text = tok.decode(gen_ids, skip_special_tokens=True)
        return text, gen_ids, None
    except Exception as e:
        return f"<ERR {type(e).__name__}: {str(e)[:200]}>", [], str(e)


# ─── Run for each inject layer ──────────────────────────
all_results = {"per_inject_layer": {}}

for INJECT_LAYER in INJECT_LAYERS:
    print(f"\n{'#'*80}\n  INJECT LAYER = E2B L{INJECT_LAYER}\n{'#'*80}", flush=True)
    cell, scales = build_cell_for_layer(INJECT_LAYER)
    current["cell"] = cell
    target_layer = text_decoder.layers[INJECT_LAYER]
    handle = target_layer.register_forward_hook(amr_hook)
    print(f"  scales: g={scales[0]:.3f} u={scales[1]:.3f} d={scales[2]:.3f}")

    layer_results = {"per_alpha": {}, "scales": list(scales)}
    for alpha in ALPHAS:
        print(f"\n  α = {alpha}", flush=True)
        layer_results["per_alpha"][alpha] = {"prompts": []}
        n_dis = 0
        for pname, ptext in PROMPTS:
            text, gids, err = gen_once(ptext, alpha)
            loop = has_repeat(gids)
            rare = has_cuneiform(text)
            empty = (text.strip() == "")
            disaster = loop or rare or empty or (err is not None)
            if disaster: n_dis += 1
            head = text.replace("\n", " ⏎ ")[:120]
            layer_results["per_alpha"][alpha]["prompts"].append({
                "pname": pname, "text": text, "loop": loop, "rare": rare,
                "empty": empty, "err": err, "disaster": disaster,
            })
            flag = "★" if disaster else " "
            print(f"    α={alpha:>4.2f}  [{flag}] {pname:<14s} → {head!r}", flush=True)
        layer_results["per_alpha"][alpha]["n_disaster"] = n_dis
        print(f"  α={alpha}: disasters {n_dis}/{len(PROMPTS)}")

    handle.remove()
    del current["cell"]
    current["cell"] = None
    torch.cuda.empty_cache()
    all_results["per_inject_layer"][INJECT_LAYER] = layer_results


# ─── Save ────────────────────────────────────────────────
all_results["meta"] = {
    "source_pool": "cprime_pool_105.json (8 QA path B - A diff)",
    "N_pool": N_pool,
    "inject_layers": INJECT_LAYERS, "alphas": ALPHAS,
    "n_prompts": len(PROMPTS), "K_topk": K_TOPK,
}
all_results["c_pool"] = c_pool
out_path = os.path.join(OUT_DIR, "sweep_Cprime_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {out_path}")


# ─── Final summary ───────────────────────────────────────
print(f"\n{'='*100}\n  FINAL SUMMARY — disaster count per (inject_layer, α)\n{'='*100}")
print(f"  {'inject':>10s}  " + "  ".join(f"α={a:>4.2f}" for a in ALPHAS))
for IL in INJECT_LAYERS:
    row = [f"{all_results['per_inject_layer'][IL]['per_alpha'][a]['n_disaster']:>3d}/{len(PROMPTS)}" for a in ALPHAS]
    print(f"  L{IL:>2}        " + "  ".join(f"{x:>8s}" for x in row))
print("\n[Done]")
