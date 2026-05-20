"""33_build_D_pool_sweep.py — 构造 D 池(本次 session 高质量产出) + 在 E2B sweep

D 池组成:
  (a) 8QA cross_qa_consistent_B 15 个 — 8 个 QA path B-A diff 都 > 0.1 的最严苛筛选
  (b) chain L55 解析的 B-favoring 神经元 ~5-7 个(B 显著 > A 的)

总规模 ~20 个,跟 C(22)、C'(105)对比看小池子高质量是否更精准。

注入 E2B L30(之前 sweep 显示 L30 比 L26 更能改答案核心)
α ∈ {0.0, 0.3, 1.0, 2.0}
"""
import os, sys, json, struct, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

OUT_DIR    = r"J:\amr\neuron_transplant\outputs"
MODEL_31B  = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B  = r"J:\amr\models\gemma-4-E2B-it"
DEVICE = "cuda:0"
DTYPE  = torch.bfloat16

INJECT_LAYER = 30
ALPHAS = [0.0, 0.3, 1.0, 2.0]
K_TOPK = 30
MAX_NEW = 80


# ─── 构造 D 池 ─────────────────────────────────────────
print("[1] 构造 D 池...", flush=True)

# (a) 8QA cross_qa_consistent_B
m = json.load(open(os.path.join(OUT_DIR, "qa_diff_8_full.json"), encoding="utf-8"))
consistent = m["cross_qa_consistent_B"][:15]
print(f"  (a) 8QA cross_consistent: {len(consistent)}")
for n in consistent:
    print(f"      L{n['layer']:>2}#{n['neuron']:<5d}  min_diff={n['min_diff']:.2f}  max_diff={n['max_diff']:.2f}")

# (b) chain L55 B-favoring drivers — 手动从 L55_drivers_code 里挑 B 显著 > A 的
# 标准: B_max > 20 AND A_max < 5 (B 强 fire, A 几乎不 fire)
l_code = json.load(open(os.path.join(OUT_DIR, "L55_drivers_code_lc_gemini.json"), encoding="utf-8"))
chain_b_picks = []
for r in l_code["top_by_diff_max"]:
    if r["B_max"] > 20 and r["A_max"] < 5:
        chain_b_picks.append({"layer": 55, "neuron": r["neuron"],
                              "A_max": r["A_max"], "B_max": r["B_max"]})
print(f"\n  (b) L55 chain B-favoring (B_max>20 AND A_max<5):")
for n in chain_b_picks:
    print(f"      L55#{n['neuron']:<5d}  A_max={n['A_max']:.2f}  B_max={n['B_max']:.2f}")
print(f"      共 {len(chain_b_picks)} 个")

# 加入 L55#1889 (虽然 A_max=157 不符合上面的 strict 条件,但是 single position B 喷发 +159,功能极强)
if 1889 not in [n["neuron"] for n in chain_b_picks]:
    chain_b_picks.append({"layer": 55, "neuron": 1889, "A_max": 157, "B_max": 159, "note": "strong single-pos B trigger"})

# 合并去重
all_neurons = {}
for n in consistent:
    all_neurons[(n["layer"], n["neuron"])] = {"source": "consistent_B", **n}
for n in chain_b_picks:
    key = (n["layer"], n["neuron"])
    if key not in all_neurons:
        all_neurons[key] = {"source": "L55_chain_B", **n}

D_pool = list(all_neurons.values())
N_pool = len(D_pool)
print(f"\n  D 池 unique: {N_pool}")
for n in D_pool:
    print(f"    L{n['layer']:>2}#{n['neuron']:<5d}  [{n['source']}]")

# 按层分组
by_layer = defaultdict(list)
for i, c in enumerate(D_pool):
    by_layer[c["layer"]].append((i, c["neuron"]))
print(f"\n  layer 分布: {dict(sorted({L: len(by_layer[L]) for L in by_layer}.items()))}")


# ─── safetensors raw read ────────────────────────────────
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


# ─── Mimic targets ────────────────────────────────────
print(f"\n[2] Load embeds + 提取 mimic targets...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b_T = embed_31b.T.contiguous()
H_e = embed_e2b.shape[1]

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
    for k, (fp_idx, _) in enumerate(items):
        gate_targets[fp_idx] = embed_e2b[g_ids[k]].mean(0).cpu()
        up_targets[fp_idx]   = embed_e2b[u_ids[k]].mean(0).cpu()
        down_targets[fp_idx] = embed_e2b[d_ids[k]].mean(0).cpu()
    del W_gate, W_up, W_down, g_rows, u_rows, d_cols, g_logits, u_logits, d_logits
    torch.cuda.empty_cache()
    print(f"  L{L:>2}  {len(items):>3d} neurons  elapsed={time.time()-t0:.1f}s")

del embed_31b, embed_31b_T
torch.cuda.empty_cache()


# ─── E2B load + AmrCellMix ────────────────────────────
print(f"\n[3] Load E2B + 构造 cell @ L{INJECT_LAYER}...", flush=True)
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
ref = text_decoder.layers[INJECT_LAYER]
gw = ref.mlp.gate_proj.weight.detach().float().cpu()
uw = ref.mlp.up_proj.weight.detach().float().cpu()
dw = ref.mlp.down_proj.weight.detach().float().cpu()
sg = gw.norm(dim=1).median().item()
su = uw.norm(dim=1).median().item()
sd = dw.norm(dim=0).median().item()
print(f"  scales: g={sg:.3f} u={su:.3f} d={sd:.3f}")
del gw, uw, dw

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

cell = AmrCellMix(H_e, N_pool).to(DEVICE)
with torch.no_grad():
    cell.gate_proj.weight.copy_(norm_to_scale(gate_targets, sg).to(DEVICE))
    cell.up_proj.weight.copy_(norm_to_scale(up_targets, su).to(DEVICE))
    cell.down_proj.weight.copy_(norm_to_scale(down_targets, sd).T.to(DEVICE).contiguous())
cell.eval()
for p in cell.parameters(): p.requires_grad = False
print(f"  cell built: gate_proj {tuple(cell.gate_proj.weight.shape)}")


# ─── Hook ─────────────────────────────────────────────
rms_eps = model.config.text_config.rms_norm_eps
def rms_norm(x):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() / torch.sqrt(var + rms_eps)).to(x.dtype)

eos_ids = [106, 1]
current = {"alpha": 0.0}

def amr_hook(mod, inp, outputs):
    if current["alpha"] == 0.0:
        return None
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    delta = cell(rms_norm(h))
    h_new = h + current["alpha"] * delta
    return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new

handle = text_decoder.layers[INJECT_LAYER].register_forward_hook(amr_hook)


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

def gen(prompt, alpha):
    current["alpha"] = alpha
    chat = tok.apply_chat_template([{"role":"user","content":prompt}],
                                    tokenize=False, add_generation_prompt=True)
    ids = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
    L_in = ids.input_ids.shape[1]
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=False,
                             eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1)
    gen_ids = out[0][L_in:].tolist()
    return tok.decode(gen_ids, skip_special_tokens=True), gen_ids

def disaster(text, ids):
    # repeat 10 same token
    for i in range(len(ids)-10):
        if len(set(ids[i:i+10])) == 1: return True
    if any(0x12000 <= ord(c) <= 0x123FF for c in text):
        if sum(1 for c in text if 0x12000 <= ord(c) <= 0x123FF) > 2:
            return True
    return text.strip() == ""


# ─── Sweep ────────────────────────────────────────────
print(f"\n[4] Sweep α ∈ {ALPHAS}, N={N_pool}, inject L{INJECT_LAYER}...\n", flush=True)
results = {"per_alpha": {}}
for alpha in ALPHAS:
    print(f"\n  === α = {alpha} ===", flush=True)
    results["per_alpha"][alpha] = []
    n_dis = 0
    for pname, ptext in PROMPTS:
        text, gids = gen(ptext, alpha)
        dis = disaster(text, gids)
        if dis: n_dis += 1
        head = text.replace("\n", " ⏎ ")[:130]
        results["per_alpha"][alpha].append({"pname": pname, "text": text, "disaster": dis})
        flag = "★" if dis else " "
        print(f"    α={alpha:.1f}  [{flag}] {pname:<14s} → {head!r}", flush=True)
    print(f"\n  α={alpha}: disasters {n_dis}/{len(PROMPTS)}")

handle.remove()


# ─── Save ─────────────────────────────────────────────
results["meta"] = {
    "pool_name": "D",
    "pool_source": "8QA cross_consistent_B ∪ L55 chain B-favoring",
    "pool_size": N_pool,
    "pool_neurons": D_pool,
    "inject_layer": INJECT_LAYER,
    "alphas": ALPHAS, "n_prompts": len(PROMPTS),
}
out_p = os.path.join(OUT_DIR, "sweep_D_results.json")
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {out_p}")

print(f"\n{'='*60}\n  FINAL SUMMARY — D pool ({N_pool} neurons) @ L{INJECT_LAYER}\n{'='*60}")
for alpha in ALPHAS:
    n_dis = sum(1 for r in results["per_alpha"][alpha] if r["disaster"])
    print(f"  α={alpha:.1f}  disasters {n_dis}/{len(PROMPTS)}")
print("\n[Done]")
