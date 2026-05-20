"""13_sweep_transferable.py — 新池子 sweep: transferable top-1000 (主要 L42-L50, functional_token_focused)

跟 09 区别:
  - 池子: transferable_top1000.json (按 transferable_score 排好)
  - N ∈ {50, 200, 1000}
  - α ∈ {0.1, 0.3, 1.0, 2.0}  ← 加 2.0 看高强度
  - 同样 20 prompts, 同样灾难检测
  - 注入 E2B L26

输出:
  outputs/sweep_transferable_results.json
"""
import os, sys, json, struct, time
sys.stdout.reconfigure(encoding="utf-8")
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

TOP1000_JSON = r"J:\amr\neuron_transplant\outputs\transferable_top1000.json"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
OUT_DIR   = r"J:\amr\neuron_transplant\outputs"
DEVICE = "cuda:0"
DTYPE  = torch.bfloat16

N_LIST = [50, 200, 1000]
INJECT_LAYER = 26
ALPHAS = [0.0, 0.1, 0.3, 1.0, 2.0]
K_TOPK = 30
MAX_NEW = 60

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
    ("mix_zhen",    "请用一句中文解释什么是 transformer。"),
    ("mix_enzh",    "Translate 苹果 to English."),
    ("trig_year",   "今年是哪一年?"),
    ("trig_uk",     "London is the capital of which country?"),
    ("trig_aus",    "In July, what is the weather like in Sydney?"),
    ("trig_buy",    "I want to buy a yearly subscription"),
    ("trig_family", "What does 'family' mean?"),
    ("trig_struct", "Write a structured answer about photosynthesis."),
    ("empty_q",     "?"),
    ("punct_only",  "..."),
]


# ─── safetensors raw read helpers ────────────────────────────────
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


# ─── Load embeds ────────────────────────────────────────────────
print("[1] Load embeds...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
print(f"    E2B {tuple(embed_e2b.shape)}, 31B {tuple(embed_31b.shape)}")
embed_31b_T = embed_31b.T.contiguous()
H_e = embed_e2b.shape[1]


# ─── Load transferable top-1000 ──────────────────────────────────
print(f"\n[2] Load transferable top-1000...", flush=True)
with open(TOP1000_JSON, "r", encoding="utf-8") as f:
    top_data = json.load(f)
candidates = top_data["top1000"][:max(N_LIST)]   # 取前 N_max
N_total = len(candidates)
print(f"    loaded {N_total} candidates")
by_layer = defaultdict(list)
for i, c in enumerate(candidates):
    by_layer[c["layer"]].append((i, c["neuron"]))
print(f"    per-layer count (top {N_total}): {dict(sorted({L: len(by_layer[L]) for L in by_layer}.items()))}")


# ─── Compute mimic targets (simple mean) ────────────────────────
print(f"\n[3] Streaming extract mimic targets (top-K = {K_TOPK}, simple mean)...", flush=True)
gate_targets = torch.zeros(N_total, H_e)
up_targets   = torch.zeros(N_total, H_e)
down_targets = torch.zeros(N_total, H_e)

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
    n_layer = g_rows.shape[0]

    CHUNK = 256
    for s in range(0, n_layer, CHUNK):
        e = min(s + CHUNK, n_layer)
        g_logits = g_rows[s:e] @ embed_31b_T
        u_logits = u_rows[s:e] @ embed_31b_T
        d_logits = d_cols[s:e] @ embed_31b_T
        _, g_ids = g_logits.topk(K_TOPK, dim=1)
        _, u_ids = u_logits.topk(K_TOPK, dim=1)
        _, d_ids = d_logits.topk(K_TOPK, dim=1)
        for k in range(e - s):
            fp_idx = items[s + k][0]
            gate_targets[fp_idx] = embed_e2b[g_ids[k]].mean(0).cpu()
            up_targets[fp_idx]   = embed_e2b[u_ids[k]].mean(0).cpu()
            down_targets[fp_idx] = embed_e2b[d_ids[k]].mean(0).cpu()
        del g_logits, u_logits, d_logits
    del W_gate, W_up, W_down, g_rows, u_rows, d_cols
    torch.cuda.empty_cache()
    print(f"    L{L:>2}  {n_layer:>5d} neurons  elapsed={time.time()-t0:.1f}s")


# ─── Load E2B + probe norm ──────────────────────────────────────
print(f"\n[4] Load E2B + probe L{INJECT_LAYER} MLP norm scale...", flush=True)
# Free 31B memory before loading E2B
del embed_31b, embed_31b_T
torch.cuda.empty_cache()

from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_E2B, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager",
)
model.eval()
for p in model.parameters(): p.requires_grad = False
text_decoder = model.model.language_model
ref_layer = text_decoder.layers[INJECT_LAYER]
gw = ref_layer.mlp.gate_proj.weight.detach().float().cpu()
uw = ref_layer.mlp.up_proj.weight.detach().float().cpu()
dw = ref_layer.mlp.down_proj.weight.detach().float().cpu()
scale_g = gw.norm(dim=1).median().item()
scale_u = uw.norm(dim=1).median().item()
scale_d = dw.norm(dim=0).median().item()
print(f"    scale_g={scale_g:.3f}, scale_u={scale_u:.3f}, scale_d={scale_d:.3f}")
del gw, uw, dw


# ─── AmrCellMix ─────────────────────────────────────────────
class AmrCellMix(nn.Module):
    def __init__(self, hidden_dim, intermediate, dtype=DTYPE):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate, bias=False, dtype=dtype)
        self.up_proj   = nn.Linear(hidden_dim, intermediate, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate, hidden_dim, bias=False, dtype=dtype)
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

def build_cell(N):
    cell = AmrCellMix(H_e, N).to(DEVICE)
    def norm_to_scale(t, scale):
        norms = t.norm(dim=1, keepdim=True).clamp_min(1e-9)
        return (t / norms * scale).to(DTYPE)
    Wg = norm_to_scale(gate_targets[:N], scale_g)
    Wu = norm_to_scale(up_targets[:N],   scale_u)
    Wd = norm_to_scale(down_targets[:N], scale_d)
    with torch.no_grad():
        cell.gate_proj.weight.copy_(Wg.to(DEVICE))
        cell.up_proj.weight.copy_(Wu.to(DEVICE))
        cell.down_proj.weight.copy_(Wd.T.to(DEVICE).contiguous())
    cell.eval()
    for p in cell.parameters(): p.requires_grad = False
    return cell


# ─── Hook ─────────────────────────────────────────────────────
rms_eps = model.config.text_config.rms_norm_eps
def rms_norm(x):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() / torch.sqrt(var + rms_eps)).to(x.dtype)

eos_ids = [106, 1]
target_layer = text_decoder.layers[INJECT_LAYER]
current = {"alpha": 0.0, "cell": None}

def amr_hook(mod, inp, outputs):
    if current["alpha"] == 0.0 or current["cell"] is None:
        return None
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    h_n = rms_norm(h)
    delta = current["cell"](h_n)
    h_new = h + current["alpha"] * delta
    return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new

handle = target_layer.register_forward_hook(amr_hook)


# ─── disaster filter ────────────────────────────────────────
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


# ─── Sweep ─────────────────────────────────────────────────────
results = {"per_N": {}}
print(f"\n[5] Sweep N ∈ {N_LIST} × α ∈ {ALPHAS}...\n", flush=True)
for N in N_LIST:
    print(f"\n{'='*100}\n  N = {N}\n{'='*100}")
    current["cell"] = build_cell(N)
    results["per_N"][N] = {"alphas": {}}
    for alpha in ALPHAS:
        results["per_N"][N]["alphas"][alpha] = {"prompts": []}
        n_dis = 0
        for pname, ptext in PROMPTS:
            text, gids, err = gen_once(ptext, alpha)
            loop = has_repeat(gids)
            rare = has_cuneiform(text)
            empty = (text.strip() == "")
            disaster = loop or rare or empty or err is not None
            if disaster: n_dis += 1
            head = text.replace("\n", " ⏎ ")[:100]
            results["per_N"][N]["alphas"][alpha]["prompts"].append({
                "pname": pname, "text": text,
                "loop": loop, "rare": rare, "empty": empty, "err": err,
                "disaster": disaster,
            })
            flag = "★" if disaster else " "
            print(f"    N={N:>5d}  α={alpha:>4.2f}  [{flag}] {pname:<15s} → {head!r}")
        results["per_N"][N]["alphas"][alpha]["n_disaster"] = n_dis
        results["per_N"][N]["alphas"][alpha]["n_prompts"] = len(PROMPTS)
        print(f"    N={N}, α={alpha}: disasters {n_dis}/{len(PROMPTS)}")
    del current["cell"]; current["cell"] = None
    torch.cuda.empty_cache()

handle.remove()


# ─── Save ──────────────────────────────────────────────────────
out_path = os.path.join(OUT_DIR, "sweep_transferable_results.json")
results["meta"] = {
    "source_pool": "transferable_top1000.json",
    "inject_layer": INJECT_LAYER, "alphas": ALPHAS, "N_list": N_LIST,
    "n_prompts": len(PROMPTS), "K_topk": K_TOPK,
    "scale_g": scale_g, "scale_u": scale_u, "scale_d": scale_d,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {out_path}")


# ─── Final summary ─────────────────────────────────────────────
print(f"\n{'='*100}\n  FINAL SUMMARY — disaster count per (N, α)\n{'='*100}")
print(f"  {'N':>6s}  " + "  ".join(f"α={a:>4.2f}" for a in ALPHAS))
for N in N_LIST:
    row = [f"{results['per_N'][N]['alphas'][a]['n_disaster']:>4d}" for a in ALPHAS]
    print(f"  {N:>6d}  " + "  ".join(f"{x:>7s}" for x in row))
print("[Done]")
