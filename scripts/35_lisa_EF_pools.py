"""35_lisa_EF_pools.py — 丽萨小姐 上 E 池 (~30) 和 F 池 (~100) 顺序跑

同条件: max_new=65535, greedy, L30, α=1.0
"""
import os, sys, json, struct, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

QA_FILE   = r"J:\amr\amr_wtf\data\claudeopusQA01.json"
OUT_DIR   = r"J:\amr\neuron_transplant\outputs"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
INJECT_LAYER = 30
ALPHA = 1.0
MAX_NEW = 65535
K_TOPK = 30


# ─── 加载 prompt ─────────────────────────
qa = json.load(open(QA_FILE, encoding="utf-8"))
prompt = qa["input"]
print(f"[0] prompt chars: {len(prompt)}")


# ─── 构造 E 池 (~30) ─────────────────────
print("\n[1] 构造 E 池(信号导向 ~30)...", flush=True)
m = json.load(open(os.path.join(OUT_DIR, "qa_diff_8_full.json"), encoding="utf-8"))

# D pool 基础 16
seen = set()
E_pool = []
for n in m["cross_qa_consistent_B"][:15]:
    key = (n["layer"], n["neuron"])
    if key not in seen:
        seen.add(key); E_pool.append({"layer": n["layer"], "neuron": n["neuron"], "src": "consistent_B"})
# L55#1889
seen.add((55, 1889)); E_pool.append({"layer": 55, "neuron": 1889, "src": "chain_L55_keystone"})

# L55 chain B-favoring 4 个(来自 chain 分析,B 强 + A ≈ 0)
chain_b_favoring = [
    {"layer": 55, "neuron": 8484, "src": "chain_L55_B"},   # A=-0.08, B=+28
    {"layer": 55, "neuron": 16539, "src": "chain_L55_B"},  # A=+0.97, B=+25
    {"layer": 55, "neuron": 2211, "src": "chain_L55_B"},   # A=+0, B=+27
    {"layer": 55, "neuron": 8220, "src": "chain_L55_B"},   # A=-0.3, B=+24
]
for n in chain_b_favoring:
    key = (n["layer"], n["neuron"])
    if key not in seen:
        seen.add(key); E_pool.append(n)

# 8QA code_functional top 5(排除已选)
added = 0
for n in m["code_functional_top"]:
    if added >= 5: break
    key = (n["layer"], n["neuron"])
    if key not in seen:
        seen.add(key); E_pool.append({"layer": n["layer"], "neuron": n["neuron"], "src": "code_functional"})
        added += 1
# 8QA lit_functional top 5(排除已选)
added = 0
for n in m["lit_functional_top"]:
    if added >= 5: break
    key = (n["layer"], n["neuron"])
    if key not in seen:
        seen.add(key); E_pool.append({"layer": n["layer"], "neuron": n["neuron"], "src": "lit_functional"})
        added += 1

print(f"  E pool: {len(E_pool)} neurons")
from collections import Counter
src_counts = Counter(n["src"] for n in E_pool)
print(f"  by src: {dict(src_counts)}")


# ─── 构造 F 池 (~100) ─────────────────────
print("\n[2] 构造 F 池(覆盖导向 ~100)...", flush=True)
F_pool = list(E_pool)
seen_F = set((n["layer"], n["neuron"]) for n in F_pool)

# 8QA code_functional top 20(在 E 已添 5,这里再加直到 20 总数)
added = 0
for n in m["code_functional_top"]:
    if added >= 20: break
    key = (n["layer"], n["neuron"])
    if key not in seen_F:
        seen_F.add(key); F_pool.append({"layer": n["layer"], "neuron": n["neuron"], "src": "code_functional"})
        added += 1
# lit_functional top 20
added = 0
for n in m["lit_functional_top"]:
    if added >= 20: break
    key = (n["layer"], n["neuron"])
    if key not in seen_F:
        seen_F.add(key); F_pool.append({"layer": n["layer"], "neuron": n["neuron"], "src": "lit_functional"})
        added += 1
# thought_functional top 20
added = 0
for n in m["thought_functional_top"]:
    if added >= 20: break
    key = (n["layer"], n["neuron"])
    if key not in seen_F:
        seen_F.add(key); F_pool.append({"layer": n["layer"], "neuron": n["neuron"], "src": "thought_functional"})
        added += 1
# GB01 anchor_B top 15
gb01 = json.load(open(os.path.join(OUT_DIR, "qa_diff_31b_GB01.json"), encoding="utf-8"))
added = 0
for n in gb01["top_B_neurons"]:
    if added >= 15: break
    key = (n["layer"], n["neuron"])
    if key not in seen_F:
        seen_F.add(key); F_pool.append({"layer": n["layer"], "neuron": n["neuron"], "src": "gb01_anchor_B"})
        added += 1

print(f"  F pool: {len(F_pool)} neurons")
src_counts_F = Counter(n["src"] for n in F_pool)
print(f"  by src: {dict(src_counts_F)}")


# ─── safetensors raw read ──────────────────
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


# ─── 加载 embeds + 计算 mimic ──────────────
print("\n[3] Load embeds...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b_T = embed_31b.T.contiguous()
H_e = embed_e2b.shape[1]

def build_targets(pool):
    by_layer = defaultdict(list)
    for i, c in enumerate(pool):
        by_layer[c["layer"]].append((i, c["neuron"]))
    N = len(pool)
    g_t = torch.zeros(N, H_e); u_t = torch.zeros(N, H_e); d_t = torch.zeros(N, H_e)
    for L in sorted(by_layer.keys()):
        items = by_layer[L]
        idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
        Wg = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()
        Wu = raw_read_31b(f"model.language_model.layers.{L}.mlp.up_proj.weight").to(DEVICE).float()
        Wd = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
        gr = Wg.index_select(0, idx); ur = Wu.index_select(0, idx); dc = Wd.index_select(1, idx).T.contiguous()
        gl = gr @ embed_31b_T; ul = ur @ embed_31b_T; dl = dc @ embed_31b_T
        _, gi = gl.topk(K_TOPK, dim=1); _, ui = ul.topk(K_TOPK, dim=1); _, di = dl.topk(K_TOPK, dim=1)
        for k, (fi, _) in enumerate(items):
            g_t[fi] = embed_e2b[gi[k]].mean(0).cpu()
            u_t[fi] = embed_e2b[ui[k]].mean(0).cpu()
            d_t[fi] = embed_e2b[di[k]].mean(0).cpu()
        del Wg, Wu, Wd, gr, ur, dc, gl, ul, dl
        torch.cuda.empty_cache()
    return g_t, u_t, d_t

print("\n[4] Mimic for E pool...", flush=True)
t = time.time()
Eg, Eu, Ed = build_targets(E_pool)
print(f"  {time.time()-t:.1f}s")

print("\n[5] Mimic for F pool...", flush=True)
t = time.time()
Fg, Fu, Fd = build_targets(F_pool)
print(f"  {time.time()-t:.1f}s")

del embed_31b, embed_31b_T
torch.cuda.empty_cache()


# ─── Load E2B + AmrCellMix infra ──────────
print("\n[6] Load E2B...", flush=True)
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
sg = ref.mlp.gate_proj.weight.detach().float().cpu().norm(dim=1).median().item()
su = ref.mlp.up_proj.weight.detach().float().cpu().norm(dim=1).median().item()
sd = ref.mlp.down_proj.weight.detach().float().cpu().norm(dim=0).median().item()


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

def build_cell(g, u, d):
    N = g.shape[0]
    cell = AmrCellMix(H_e, N).to(DEVICE)
    with torch.no_grad():
        cell.gate_proj.weight.copy_(norm_to_scale(g, sg).to(DEVICE))
        cell.up_proj.weight.copy_(norm_to_scale(u, su).to(DEVICE))
        cell.down_proj.weight.copy_(norm_to_scale(d, sd).T.to(DEVICE).contiguous())
    cell.eval()
    for p in cell.parameters(): p.requires_grad = False
    return cell


rms_eps = model.config.text_config.rms_norm_eps
def rms_norm(x):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() / torch.sqrt(var + rms_eps)).to(x.dtype)

eos_ids = [106, 1]
state = {"cell": None, "alpha": 0.0}
def amr_hook(mod, inp, outputs):
    if state["alpha"] == 0.0 or state["cell"] is None:
        return None
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    delta = state["cell"](rms_norm(h))
    h_new = h + state["alpha"] * delta
    return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new

handle = text_decoder.layers[INJECT_LAYER].register_forward_hook(amr_hook)


# ─── Generate ──────────────────────────────
chat = tok.apply_chat_template([{"role":"user","content":prompt}],
                                tokenize=False, add_generation_prompt=True)
ids = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
L_in = ids.input_ids.shape[1]
print(f"\n[7] Input tokens: {L_in}, max_new={MAX_NEW}\n")


def gen_save(label, cell, out_path):
    state["cell"] = cell; state["alpha"] = ALPHA if cell is not None else 0.0
    print(f"  ===== {label} =====", flush=True)
    t = time.time()
    with torch.no_grad():
        out = model.generate(
            **ids, max_new_tokens=MAX_NEW, do_sample=False,
            eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1,
        )
    gen_ids = out[0][L_in:].tolist()
    while gen_ids and gen_ids[-1] in eos_ids:
        gen_ids = gen_ids[:-1]
    text = tok.decode(gen_ids, skip_special_tokens=True)
    dt = time.time() - t
    print(f"  gen tokens: {len(gen_ids)}, time: {dt:.1f}s, rate: {len(gen_ids)/dt:.1f} tok/s")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  saved: {out_path}")
    return len(gen_ids), dt


# E pool
ce = build_cell(Eg, Eu, Ed)
ne, te = gen_save(f"E pool ({len(E_pool)})", ce, os.path.join(OUT_DIR, f"lisa_04_Epool{len(E_pool)}_L30_a1.0.txt"))
del ce; state["cell"] = None
torch.cuda.empty_cache()

# F pool
cf = build_cell(Fg, Fu, Fd)
nf, tf = gen_save(f"F pool ({len(F_pool)})", cf, os.path.join(OUT_DIR, f"lisa_05_Fpool{len(F_pool)}_L30_a1.0.txt"))

handle.remove()


print(f"\n{'='*60}\nE pool: {len(E_pool)} neurons -> {ne} tokens ({te:.1f}s)")
print(f"F pool: {len(F_pool)} neurons -> {nf} tokens ({tf:.1f}s)")
print(f"{'='*60}\n[Done]")
