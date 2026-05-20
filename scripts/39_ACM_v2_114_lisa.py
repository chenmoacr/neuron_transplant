"""39_ACM_v2_114_lisa.py — ACM_v2 = 105 (functional) + 9 (knowledge, L48#12938 downstream)

方案 B (用户指定): 把 L48#12938 的 9 个 knowledge 下游加入 ACM,
                  仍单层注入 L30 alpha=1.0, 跑同一个丽萨 prompt 看效果.

对照:
  lisa_01_baseline.txt              (无注入)
  lisa_05_Fpool105_L30_a1.0.txt     (105 functional 注入)
  lisa_07_Gpool114_L30_a1.0.txt     (本脚本, 105+9 注入)

如果 lisa_07 比 lisa_05 有"知识性增强"(更具体的概念引用 / 更深入的批评),
则验证 functional → knowledge 链路确实可以通过 ACM 传递, 下一步分拆 ACM_L1/L2.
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
QA_FILE   = ROOT / "amr_wtf" / "data" / "claudeopusQA01.json"
OUT_DIR   = ROOT / "neuron_transplant" / "outputs"
MODEL_31B = ROOT / "models" / "gemma-4-31B-it-resharded"
MODEL_E2B = ROOT / "models" / "gemma-4-E2B-it"
POOL_F    = OUT_DIR / "cprime_pool_105.json"
LINKS     = OUT_DIR / "downstream_links_105_classified.json"
OUT_FILE  = OUT_DIR / "lisa_07_Gpool114_L30_a1.0.txt"
META_OUT  = OUT_DIR / "lisa_07_summary.json"

DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
INJECT_LAYER = 30
ALPHA = 1.0
MAX_NEW = 65535
K_TOPK = 30   # mimic target top-K tokens

# ─── 构造 G 池 = F (105) + 9 knowledge downstream of L48#12938 ───
print("[0] Build G pool (114 = 105 + 9 knowledge downstream)...", flush=True)
F_pool = json.load(open(POOL_F, encoding="utf-8"))
print(f"  F pool: {len(F_pool)} neurons")

# 9 个 L48#12938 的 knowledge 下游 (来自 38 号脚本输出, 全 gate-arm 命中)
NEW_KNOWLEDGE = [
    {"layer": 49, "neuron": 1631,  "source_group": "downstream_L48#12938", "kind": "knowledge_topic",  "via_arm": "gate", "cos": -0.129},
    {"layer": 49, "neuron": 14326, "source_group": "downstream_L48#12938", "kind": "knowledge_topic",  "via_arm": "gate", "cos": -0.137},
    {"layer": 49, "neuron": 20404, "source_group": "downstream_L48#12938", "kind": "knowledge_topic",  "via_arm": "gate", "cos": -0.130},
    {"layer": 50, "neuron": 4896,  "source_group": "downstream_L48#12938", "kind": "knowledge_strong", "via_arm": "gate", "cos": -0.146},
    {"layer": 51, "neuron": 5953,  "source_group": "downstream_L48#12938", "kind": "knowledge_topic",  "via_arm": "gate", "cos": -0.147},
    {"layer": 52, "neuron": 19129, "source_group": "downstream_L48#12938", "kind": "knowledge_topic",  "via_arm": "gate", "cos": -0.111},
    {"layer": 53, "neuron": 11111, "source_group": "downstream_L48#12938", "kind": "knowledge_strong", "via_arm": "gate", "cos": -0.131},
    {"layer": 55, "neuron": 20612, "source_group": "downstream_L48#12938", "kind": "knowledge_topic",  "via_arm": "gate", "cos": -0.116},
    {"layer": 56, "neuron": 12058, "source_group": "downstream_L48#12938", "kind": "knowledge_topic",  "via_arm": "gate", "cos": -0.106},
]

# 去重 (确保 9 个不在 105 池里)
F_keys = set((r["layer"], r["neuron"]) for r in F_pool)
to_add = [r for r in NEW_KNOWLEDGE if (r["layer"], r["neuron"]) not in F_keys]
print(f"  9 knowledge candidates, {len(to_add)} not already in F pool")

G_pool = list(F_pool) + to_add
print(f"  G pool: {len(G_pool)} neurons "
      f"(F_pool: 105, +knowledge: {len(to_add)})", flush=True)

# ─── 加载 prompt ─────────────────────────
qa = json.load(open(QA_FILE, encoding="utf-8"))
prompt = qa["input"]
print(f"\n[1] prompt chars: {len(prompt)}", flush=True)


# ─── safetensors raw read ────────────────────────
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


# ─── 构造 mimic targets ─────────────────────
print(f"\n[2] 构造 mimic targets (114 neurons × 3 arms × top-{K_TOPK} → mean embed)...",
      flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b_T = embed_31b.T.contiguous()
H_e = embed_e2b.shape[1]
N_pool = len(G_pool)
gt = torch.zeros(N_pool, H_e)
ut = torch.zeros(N_pool, H_e)
dt = torch.zeros(N_pool, H_e)
by_layer = defaultdict(list)
for i, c in enumerate(G_pool):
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
print(f"  mimic targets: gt/ut/dt {tuple(gt.shape)}", flush=True)


# ─── 加载 E2B ─────────────────────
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

# ─── 构造 AmrCellMix (复用 36 号 / 35 号的 norm 缩放) ─────
print(f"\n[4] Build AmrCellMix (N={N_pool}, inject_layer=L{INJECT_LAYER}, α={ALPHA})...",
      flush=True)
ref = text_decoder.layers[INJECT_LAYER]
sg = ref.mlp.gate_proj.weight.detach().float().cpu().norm(dim=1).median().item()
su = ref.mlp.up_proj.weight.detach().float().cpu().norm(dim=1).median().item()
sd = ref.mlp.down_proj.weight.detach().float().cpu().norm(dim=0).median().item()
print(f"  E2B L{INJECT_LAYER} scale (median row norm): gate={sg:.3f} up={su:.3f} down={sd:.3f}")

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

def amr_hook(mod, inp, outputs):
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    h_new = h + ALPHA * cell(rms_norm(h))
    return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new

hook = text_decoder.layers[INJECT_LAYER].register_forward_hook(amr_hook)


# ─── Generate ─────────────────────
print(f"\n[5] Generate ...", flush=True)
chat = tok.apply_chat_template([{"role":"user","content":prompt}],
                                tokenize=False, add_generation_prompt=True)
ids_in = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
L_in = ids_in.input_ids.shape[1]
print(f"  input tokens: {L_in}", flush=True)

eos_ids = [106, 1]  # <end_of_turn>, <eos>
t0 = time.time()
with torch.no_grad():
    out = model.generate(**ids_in, max_new_tokens=MAX_NEW, do_sample=False,
                         eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1)
gen_ids = out[0][L_in:].tolist()
while gen_ids and gen_ids[-1] in eos_ids:
    gen_ids = gen_ids[:-1]
text = tok.decode(gen_ids, skip_special_tokens=True)
dt_gen = time.time() - t0
print(f"  gen tokens: {len(gen_ids)}, time: {dt_gen:.1f}s", flush=True)
print(f"  first 200 chars: {text[:200]}", flush=True)

with open(OUT_FILE, "w", encoding="utf-8") as f:
    f.write(text)
print(f"\n[save] {OUT_FILE}", flush=True)

# meta
json.dump({
    "N_pool": N_pool,
    "F_pool_size": len(F_pool),
    "knowledge_added": len(to_add),
    "inject_layer": INJECT_LAYER,
    "alpha": ALPHA,
    "input_tokens": L_in,
    "gen_tokens": len(gen_ids),
    "elapsed_s": round(dt_gen, 2),
    "added_neurons": to_add,
    "output_file": str(OUT_FILE),
}, open(META_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"[save] {META_OUT}", flush=True)

hook.remove()
print("\n[Done]")
