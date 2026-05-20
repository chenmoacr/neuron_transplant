"""22_sweep_C_pool.py — 用 GB01 B-active L41-L57 真神经元构造 AmrCellMix,注入 E2B L26 测试

C pool: 22 个 31B 神经元 (来自 outputs/c_pool_L41-L57.json),已排除 L58/L59 末端激活汇

流程:
  1. 从 31B safetensors raw-read 这 22 个的 gate/up/down 行
  2. 通过 31B embed.T 算 top-K vocab logits, 取 top-K=30 ids
  3. mimic target = E2B embed[ids].mean(0)  → 在 E2B 1536 维空间的对称向量
  4. Build AmrCellMix(hidden=1536, intermediate=22), 行/列 norm scaled to E2B L26 中位数
  5. Hook E2B L26: h_new = h + α * cell(rms_norm(h))
  6. 跑 20 prompts × α ∈ {0.0, 0.3, 1.0, 2.0}, 记录文本 + disaster 标记

输出:
  outputs/sweep_C_mimic_inspect.json   — 每神经元 top-K vocab ids 和 mimic norm
  outputs/sweep_C_results.json         — 所有输出 + disaster
"""
import os, sys, json, struct, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

C_POOL_JSON = r"J:\amr\neuron_transplant\outputs\c_pool_L41-L57.json"
MODEL_31B   = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B   = r"J:\amr\models\gemma-4-E2B-it"
OUT_DIR     = r"J:\amr\neuron_transplant\outputs"

DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
INJECT_LAYER = 26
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
print("[1] Load embeds (31B + E2B)...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
print(f"    E2B {tuple(embed_e2b.shape)}, 31B {tuple(embed_31b.shape)}")
embed_31b_T = embed_31b.T.contiguous()
H_e = embed_e2b.shape[1]


# ─── Load C pool ──────────────────────────────────────────────
print(f"\n[2] Load C pool...", flush=True)
with open(C_POOL_JSON, "r", encoding="utf-8") as f:
    c_pool = json.load(f)
N_pool = len(c_pool)
print(f"    {N_pool} neurons")
by_layer = defaultdict(list)
for i, c in enumerate(c_pool):
    by_layer[c["layer"]].append((i, c["neuron"]))
print(f"    per-layer count: {dict(sorted({L: len(by_layer[L]) for L in by_layer}.items()))}")


# ─── Compute mimic targets ────────────────────────────────────
print(f"\n[3] Extract 31B weights + compute mimic targets (top-K={K_TOPK}, simple mean)...", flush=True)
gate_targets = torch.zeros(N_pool, H_e)
up_targets   = torch.zeros(N_pool, H_e)
down_targets = torch.zeros(N_pool, H_e)
mimic_inspect = []   # 检查用

t0 = time.time()
for L in sorted(by_layer.keys()):
    items = by_layer[L]
    func_idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    W_gate = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()
    W_up   = raw_read_31b(f"model.language_model.layers.{L}.mlp.up_proj.weight").to(DEVICE).float()
    W_down = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    g_rows = W_gate.index_select(0, func_idx)         # [n_at_L, H_31]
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
        # inspect: top-5 of each
        mimic_inspect.append({
            "rank": c_pool[fp_idx]["rank"],
            "layer": L, "neuron": neuron_id,
            "score_A": c_pool[fp_idx]["score_A"],
            "score_B": c_pool[fp_idx]["score_B"],
            "diff": c_pool[fp_idx]["diff"],
            "g_top5_ids": g_ids[k, :5].tolist(),
            "u_top5_ids": u_ids[k, :5].tolist(),
            "d_top5_ids": d_ids[k, :5].tolist(),
            "g_target_norm": float(gate_targets[fp_idx].norm()),
            "u_target_norm": float(up_targets[fp_idx].norm()),
            "d_target_norm": float(down_targets[fp_idx].norm()),
        })
    del W_gate, W_up, W_down, g_rows, u_rows, d_cols, g_logits, u_logits, d_logits
    torch.cuda.empty_cache()
    elapsed = time.time() - t0
    print(f"    L{L:>2}  {len(items):>2d} neurons  elapsed={elapsed:.1f}s")

print(f"\n    Mimic targets shape: gate {tuple(gate_targets.shape)}")
print(f"    Mean ||gate_target|| = {gate_targets.norm(dim=1).mean():.3f}")
print(f"    Mean ||up_target||   = {up_targets.norm(dim=1).mean():.3f}")
print(f"    Mean ||down_target|| = {down_targets.norm(dim=1).mean():.3f}")

# free 31B embed
del embed_31b, embed_31b_T
torch.cuda.empty_cache()


# ─── Inspect mimic targets via E2B tokenizer ──────────────────
print(f"\n[4] Sample mimic inspection (first 5 neurons)...", flush=True)
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
for ins in mimic_inspect[:5]:
    g_toks = [tok.decode([i]) for i in ins["g_top5_ids"]]
    d_toks = [tok.decode([i]) for i in ins["d_top5_ids"]]
    print(f"    L{ins['layer']}#{ins['neuron']}: gate={g_toks} | down={d_toks}")


# ─── Save inspect ─────────────────────────────────────────────
inspect_out = os.path.join(OUT_DIR, "sweep_C_mimic_inspect.json")
with open(inspect_out, "w", encoding="utf-8") as f:
    json.dump({"meta": {"N": N_pool, "K_topk": K_TOPK},
               "neurons": mimic_inspect}, f, ensure_ascii=False, indent=2)
print(f"    [saved] {inspect_out}")


# ─── Load E2B + probe norm ────────────────────────────────────
print(f"\n[5] Load E2B + probe L{INJECT_LAYER} MLP norm scale...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_E2B, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager",
    low_cpu_mem_usage=True,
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


# ─── AmrCellMix ───────────────────────────────────────────────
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

print(f"\n[6] Build AmrCellMix(N={N_pool}) scaled to E2B L{INJECT_LAYER} norms...", flush=True)
cell = AmrCellMix(H_e, N_pool).to(DEVICE)
Wg = norm_to_scale(gate_targets, scale_g)
Wu = norm_to_scale(up_targets,   scale_u)
Wd = norm_to_scale(down_targets, scale_d)
with torch.no_grad():
    cell.gate_proj.weight.copy_(Wg.to(DEVICE))
    cell.up_proj.weight.copy_(Wu.to(DEVICE))
    cell.down_proj.weight.copy_(Wd.T.to(DEVICE).contiguous())
cell.eval()
for p in cell.parameters(): p.requires_grad = False
print(f"    cell built, gate_proj.shape = {tuple(cell.gate_proj.weight.shape)}")


# ─── Hook ─────────────────────────────────────────────────────
rms_eps = model.config.text_config.rms_norm_eps
def rms_norm(x):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() / torch.sqrt(var + rms_eps)).to(x.dtype)

eos_ids = [106, 1]
target_layer = text_decoder.layers[INJECT_LAYER]
current = {"alpha": 0.0, "trace": False, "trace_data": None}

def amr_hook(mod, inp, outputs):
    if current["alpha"] == 0.0:
        return None
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    h_n = rms_norm(h)
    delta = current["cell"](h_n)
    # 记录该 step neurons 激活情况(只在 trace 模式)
    if current["trace"]:
        # cell internal: SiLU(gate)*up activation, shape [B, L, N]
        g_act = current["cell"].gate_proj(h_n)
        u_act = current["cell"].up_proj(h_n)
        intermediate = F.silu(g_act) * u_act
        # 取 last token, abs.mean
        last_pos_act = intermediate[0, -1, :].abs().float().cpu()
        current["trace_data"].append(last_pos_act)
    h_new = h + current["alpha"] * delta
    return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new

current["cell"] = cell
handle = target_layer.register_forward_hook(amr_hook)


# ─── disaster filters ────────────────────────────────────────
def has_repeat(ids, k=10):
    if len(ids) < k: return False
    for i in range(len(ids) - k + 1):
        if len(set(ids[i:i+k])) == 1: return True
    return False

def has_cuneiform(text):
    return sum(1 for c in text if 0x12000 <= ord(c) <= 0x123FF) > 2

def gen_once(prompt, alpha, trace=False):
    current["alpha"] = alpha
    current["trace"] = trace
    current["trace_data"] = [] if trace else None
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
        trace_data = current["trace_data"]
        return text, gen_ids, None, trace_data
    except Exception as e:
        return f"<ERR {type(e).__name__}: {str(e)[:200]}>", [], str(e), None


# ─── Sweep ────────────────────────────────────────────────────
results = {"per_alpha": {}}
print(f"\n[7] Sweep α ∈ {ALPHAS}, N={N_pool}, inject L{INJECT_LAYER}...\n", flush=True)

# Special pass for α=1.0 with trace: 记录 cell 内部使用情况
ALPHA_TRACE = 1.0

for alpha in ALPHAS:
    print(f"\n{'='*100}\n  α = {alpha}\n{'='*100}")
    results["per_alpha"][alpha] = {"prompts": []}
    n_dis = 0
    for pname, ptext in PROMPTS:
        do_trace = (alpha == ALPHA_TRACE)
        text, gids, err, trace = gen_once(ptext, alpha, trace=do_trace)
        loop = has_repeat(gids)
        rare = has_cuneiform(text)
        empty = (text.strip() == "")
        disaster = loop or rare or empty or (err is not None)
        if disaster: n_dis += 1
        head = text.replace("\n", " ⏎ ")[:150]
        # trace summary: 哪些 cell-neuron 被激活
        if trace is not None and len(trace) > 0:
            # last-step trace
            last_act = trace[-1]   # [N_pool]
            top3 = last_act.topk(3)
            used_neurons = [(top3.indices[i].item(), top3.values[i].item()) for i in range(3)]
        else:
            used_neurons = None
        rec = {"pname": pname, "alpha": alpha, "text": text,
               "loop": loop, "rare": rare, "empty": empty, "err": err,
               "disaster": disaster,
               "used_neurons_top3": used_neurons}
        results["per_alpha"][alpha]["prompts"].append(rec)
        flag = "★" if disaster else " "
        used_str = ""
        if used_neurons:
            used_str = "  [used: " + ",".join(f"#{i}={v:.2f}" for i,v in used_neurons) + "]"
        print(f"    α={alpha:>4.2f}  [{flag}] {pname:<14s} → {head!r}{used_str}")
    results["per_alpha"][alpha]["n_disaster"] = n_dis
    print(f"\n  α={alpha}: disasters {n_dis}/{len(PROMPTS)}")

handle.remove()


# ─── Save ─────────────────────────────────────────────────────
results["meta"] = {
    "source_pool": "c_pool_L41-L57.json (B-active L41-L57 from GB01 diff)",
    "N_pool": N_pool,
    "inject_layer": INJECT_LAYER,
    "alphas": ALPHAS,
    "n_prompts": len(PROMPTS),
    "K_topk": K_TOPK,
    "scale_g": scale_g, "scale_u": scale_u, "scale_d": scale_d,
}
results["c_pool"] = c_pool
out_path = os.path.join(OUT_DIR, "sweep_C_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {out_path}")


# ─── Final summary ───────────────────────────────────────────
print(f"\n{'='*100}\n  FINAL SUMMARY — disaster count per α\n{'='*100}")
print(f"  {'α':>6s}  disasters/{len(PROMPTS)}")
for alpha in ALPHAS:
    n = results["per_alpha"][alpha]["n_disaster"]
    print(f"  {alpha:>6.2f}  {n:>3d}/{len(PROMPTS)}")
print("\n[Done]")
