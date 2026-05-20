"""42_ACM_v3_inject_L11.py — ACM_v3 (11 depth neurons) 注入 E2B L11 (FV L/3)

α-sweep [1.0, 2.0, 4.0] (小池容许大 α). Greedy generate 同一个 lisa prompt.
保存 lisa_08_ACMv3_depth_L11_a{1,2,4}.txt.

对照基线已存在:
  lisa_01_baseline.txt         — 无注入
  lisa_05_Fpool105_L30_a1.0    — 105 池 L30 注入
  lisa_07_Gpool114_L30_a1.0    — 105+9 knowledge L30 注入
"""
import os, sys, json, struct, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"J:\amr")
QA_FILE     = ROOT / "amr_wtf" / "data" / "claudeopusQA01.json"
OUT_DIR     = ROOT / "neuron_transplant" / "outputs"
MODEL_31B   = ROOT / "models" / "gemma-4-31B-it-resharded"
MODEL_E2B   = ROOT / "models" / "gemma-4-E2B-it"
POOL_V3     = OUT_DIR / "acm_v3_depth_pool.json"

DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
INJECT_LAYER = 11    # FV's L/3 for 35-layer E2B
ALPHAS = [1.0, 2.0, 4.0]
MAX_NEW = 65535
K_TOPK = 30


# ─── 加载 ACM_v3 池 (11 neurons) ───
print(f"[0] Load ACM_v3 depth subpool from {POOL_V3.name}", flush=True)
pool_data = json.load(open(POOL_V3, encoding="utf-8"))
pool = pool_data["subpool"]
print(f"  pool: {len(pool)} neurons", flush=True)
for r in pool:
    print(f"    L{r['layer']:>2}#{r['neuron']:<6}  v32={r['v32_class']:<28}  "
          f"θd={r['theta_depth']:+.3f} θt={r['theta_thought']:+.3f}")


# ─── 加载 prompt ───
qa = json.load(open(QA_FILE, encoding="utf-8"))
prompt = qa["input"]
print(f"\n[1] prompt chars: {len(prompt)}", flush=True)


# ─── safetensors raw read ───
DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
with open(MODEL_31B / "model.safetensors.index.json", "r", encoding="utf-8") as f:
    weight_map_31b = json.load(f)["weight_map"]
shard_cache = {}
def raw_read_31b(key):
    sn = weight_map_31b[key]
    if sn not in shard_cache:
        p = MODEL_31B / sn
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8")); hdr.pop("__metadata__", None)
        shard_cache[sn] = (hdr, hlen, p)
    hdr, hlen, p = shard_cache[sn]; mm = hdr[key]
    s = 8 + hlen + mm["data_offsets"][0]
    sz = mm["data_offsets"][1] - mm["data_offsets"][0]
    with open(p, "rb") as f:
        f.seek(s); raw = f.read(sz)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[mm["dtype"]]).reshape(mm["shape"])

E2B_SAFETENSORS = MODEL_E2B / "model.safetensors"
with open(E2B_SAFETENSORS, "rb") as f:
    hlen_e2b = struct.unpack("<Q", f.read(8))[0]
    hdr_e2b = json.loads(f.read(hlen_e2b).decode("utf-8")); hdr_e2b.pop("__metadata__", None)
def raw_read_e2b(key):
    mm = hdr_e2b[key]
    s = 8 + hlen_e2b + mm["data_offsets"][0]
    sz = mm["data_offsets"][1] - mm["data_offsets"][0]
    with open(E2B_SAFETENSORS, "rb") as f:
        f.seek(s); raw = f.read(sz)
    return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[mm["dtype"]]).reshape(mm["shape"])


# ─── 构造 mimic targets ───
print(f"\n[2] 构造 mimic targets ({len(pool)} neurons × 3 arms × top-{K_TOPK})...",
      flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b_T = embed_31b.T.contiguous()
H_e = embed_e2b.shape[1]
N_pool = len(pool)
gt = torch.zeros(N_pool, H_e)
ut = torch.zeros(N_pool, H_e)
dt = torch.zeros(N_pool, H_e)
by_layer = defaultdict(list)
for i, c in enumerate(pool):
    by_layer[c["layer"]].append((i, c["neuron"]))

for L in sorted(by_layer.keys()):
    items = by_layer[L]
    idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    Wg = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()
    Wu = raw_read_31b(f"model.language_model.layers.{L}.mlp.up_proj.weight").to(DEVICE).float()
    Wd = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    gr = Wg.index_select(0, idx)
    ur = Wu.index_select(0, idx)
    dc = Wd.index_select(1, idx).T.contiguous()
    _, gi = (gr @ embed_31b_T).topk(K_TOPK, dim=1)
    _, ui = (ur @ embed_31b_T).topk(K_TOPK, dim=1)
    _, di = (dc @ embed_31b_T).topk(K_TOPK, dim=1)
    for k, (fi, _) in enumerate(items):
        gt[fi] = embed_e2b[gi[k]].mean(0).cpu()
        ut[fi] = embed_e2b[ui[k]].mean(0).cpu()
        dt[fi] = embed_e2b[di[k]].mean(0).cpu()
    del Wg, Wu, Wd, gr, ur, dc
    torch.cuda.empty_cache()
    print(f"  L{L}: built {len(items)} mimic targets", flush=True)
del embed_31b, embed_31b_T
torch.cuda.empty_cache()


# ─── 加载 E2B ───
print(f"\n[3] Load E2B...", flush=True)
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
model = Gemma4ForConditionalGeneration.from_pretrained(
    MODEL_E2B, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager",
    low_cpu_mem_usage=True,
)
for p in model.parameters(): p.requires_grad = False
text_decoder = model.model.language_model


# ─── 构造 AmrCellMix ───
print(f"\n[4] Build AmrCellMix (N={N_pool}, L{INJECT_LAYER})...", flush=True)
ref = text_decoder.layers[INJECT_LAYER]
sg = ref.mlp.gate_proj.weight.detach().float().cpu().norm(dim=1).median().item()
su = ref.mlp.up_proj.weight.detach().float().cpu().norm(dim=1).median().item()
sd = ref.mlp.down_proj.weight.detach().float().cpu().norm(dim=0).median().item()
print(f"  E2B L{INJECT_LAYER} norms: gate={sg:.3f} up={su:.3f} down={sd:.3f}", flush=True)

class AmrCellMix(nn.Module):
    def __init__(self, hd, intr, dtype=DTYPE):
        super().__init__()
        self.gate_proj = nn.Linear(hd, intr, bias=False, dtype=dtype)
        self.up_proj   = nn.Linear(hd, intr, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intr, hd, bias=False, dtype=dtype)
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

def n2s(t, s):
    nm = t.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return (t / nm * s).to(DTYPE)

cell = AmrCellMix(H_e, N_pool).to(DEVICE)
with torch.no_grad():
    cell.gate_proj.weight.copy_(n2s(gt, sg).to(DEVICE))
    cell.up_proj.weight.copy_(n2s(ut, su).to(DEVICE))
    cell.down_proj.weight.copy_(n2s(dt, sd).T.to(DEVICE).contiguous())
cell.eval()
for p in cell.parameters(): p.requires_grad = False

rms_eps = model.config.text_config.rms_norm_eps
def rms_norm(x):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() / torch.sqrt(var + rms_eps)).to(x.dtype)

# 全局 alpha (会被每次循环覆盖)
state = {"alpha": 1.0}
def amr_hook(mod, inp, outputs):
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    h_new = h + state["alpha"] * cell(rms_norm(h))
    return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new

hook = text_decoder.layers[INJECT_LAYER].register_forward_hook(amr_hook)


# ─── α-sweep ───
chat = tok.apply_chat_template([{"role":"user","content":prompt}],
                                tokenize=False, add_generation_prompt=True)
ids_in = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
L_in = ids_in.input_ids.shape[1]
eos_ids = [106, 1]
results = []

for alpha in ALPHAS:
    state["alpha"] = alpha
    print(f"\n[5.α={alpha}] Generate ...", flush=True)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**ids_in, max_new_tokens=MAX_NEW, do_sample=False,
                             eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1)
    gen_ids = out[0][L_in:].tolist()
    while gen_ids and gen_ids[-1] in eos_ids:
        gen_ids = gen_ids[:-1]
    text = tok.decode(gen_ids, skip_special_tokens=True)
    dt_gen = time.time() - t0
    print(f"  α={alpha}: gen={len(gen_ids)} tok in {dt_gen:.1f}s", flush=True)
    print(f"  first 150: {text[:150]}", flush=True)

    out_path = OUT_DIR / f"lisa_08_ACMv3_depth_L{INJECT_LAYER}_a{alpha}.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    results.append({"alpha": alpha, "gen_tokens": len(gen_ids),
                    "elapsed_s": round(dt_gen, 1),
                    "first_200": text[:200],
                    "out_file": str(out_path)})

hook.remove()

# Save meta
json.dump({
    "N_pool": N_pool,
    "inject_layer": INJECT_LAYER,
    "alphas": ALPHAS,
    "input_tokens": L_in,
    "pool_summary": {
        "layers": sorted(set(r["layer"] for r in pool)),
        "v32_dist": {k: sum(1 for r in pool if r["v32_class"]==k)
                     for k in {r["v32_class"] for r in pool}},
        "src_groups": {k: sum(1 for r in pool if r["source_group"]==k)
                       for k in {r["source_group"] for r in pool}},
    },
    "runs": results,
}, open(OUT_DIR / "lisa_08_acmv3_summary.json", "w", encoding="utf-8"),
   ensure_ascii=False, indent=2)
print(f"\n[saved summary] lisa_08_acmv3_summary.json", flush=True)
print("\n[Done]")
