"""34_lisa_three_configs.py — 丽萨小姐 三组对比生成

三个配置:
  1. baseline           — E2B 无注入
  2. D pool (16)        — 高质量精选 (15 cross_consistent_B + L55#1889)
  3. full QA-diff (~256) — 所有 B-active QA 差分神经元 union

设置:
  max_new_tokens = 65535
  greedy (do_sample=False)
  inject_layer = E2B L30
  α = 1.0 (注入组)

输出 3 个 txt 文件 + 1 个汇总 json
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


# ─── 加载 prompt ────────────────────────────────────────
print("[1] Load 丽萨小姐 prompt...", flush=True)
qa = json.load(open(QA_FILE, encoding="utf-8"))
prompt = qa["input"]
print(f"  prompt chars: {len(prompt)}")


# ─── 构造 D pool (16) ───────────────────────────────────
print("\n[2] 构造 D 池 (16 个高质量候选)...", flush=True)
m = json.load(open(os.path.join(OUT_DIR, "qa_diff_8_full.json"), encoding="utf-8"))
D_pool = list(m["cross_qa_consistent_B"][:15])
# 加 L55#1889(刚解剖的 keystone)
D_pool.append({"layer": 55, "neuron": 1889, "source": "chain_L55_deep"})
print(f"  D pool size: {len(D_pool)}")


# ─── 构造 full QA-diff pool (所有 B-active union) ───────
print("\n[3] 构造 full QA-diff 池(所有 B-active union)...", flush=True)
full_set = set()
# GB01 anchor
gb01 = json.load(open(os.path.join(OUT_DIR, "qa_diff_31b_GB01.json"), encoding="utf-8"))
for n in gb01["top_B_neurons"]:
    full_set.add((n["layer"], n["neuron"]))
# GB01 dual top 100
dual = json.load(open(os.path.join(OUT_DIR, "gb01_diff_both_signs.json"), encoding="utf-8"))
for n in dual["B_active_top"]:
    full_set.add((n["layer"], n["neuron"]))
# 8QA cross consistent
for n in m["cross_qa_consistent_B"]:
    full_set.add((n["layer"], n["neuron"]))
# 8QA group-specific functional
for src in ["lit_functional_top", "code_functional_top", "thought_functional_top"]:
    for n in m[src]:
        full_set.add((n["layer"], n["neuron"]))
# transplant_candidate_pool (C' 105)
for n in m["transplant_candidate_pool"]:
    full_set.add((n["layer"], n["neuron"]))
# multi-QA cross-task
mq = json.load(open(os.path.join(OUT_DIR, "multi_qa_analysis.json"), encoding="utf-8"))
for src in ["code_specific_top50", "literature_specific_top50"]:
    for n in mq[src]:
        full_set.add((n["layer"], n["neuron"]))

full_pool = sorted([{"layer": L, "neuron": ni} for L, ni in full_set], key=lambda x: (x["layer"], x["neuron"]))
print(f"  full pool size: {len(full_pool)}")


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


# ─── 计算两个池的 mimic targets ────────────────────────
def build_targets(pool):
    by_layer = defaultdict(list)
    for i, c in enumerate(pool):
        by_layer[c["layer"]].append((i, c["neuron"]))
    N = len(pool)
    gate_targets = torch.zeros(N, H_e)
    up_targets   = torch.zeros(N, H_e)
    down_targets = torch.zeros(N, H_e)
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
        del W_gate, W_up, W_down, g_rows, u_rows, d_cols
        torch.cuda.empty_cache()
    return gate_targets, up_targets, down_targets


print("\n[4] Load embeds...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
embed_31b_T = embed_31b.T.contiguous()
H_e = embed_e2b.shape[1]
print(f"  E2B {tuple(embed_e2b.shape)}, 31B {tuple(embed_31b.shape)}")

print("\n[5] 计算 D 池 mimic targets...", flush=True)
t0 = time.time()
D_gate, D_up, D_down = build_targets(D_pool)
print(f"  done in {time.time()-t0:.1f}s")

print("\n[6] 计算 full 池 mimic targets...", flush=True)
t0 = time.time()
F_gate, F_up, F_down = build_targets(full_pool)
print(f"  done in {time.time()-t0:.1f}s")

del embed_31b, embed_31b_T
torch.cuda.empty_cache()


# ─── Load E2B ─────────────────────────────────────────
print("\n[7] Load E2B...", flush=True)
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
print(f"  scales: g={sg:.3f} u={su:.3f} d={sd:.3f}")


# ─── AmrCellMix ───────────────────────────────────────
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

def build_cell(gate, up, down):
    N = gate.shape[0]
    cell = AmrCellMix(H_e, N).to(DEVICE)
    with torch.no_grad():
        cell.gate_proj.weight.copy_(norm_to_scale(gate, sg).to(DEVICE))
        cell.up_proj.weight.copy_(norm_to_scale(up, su).to(DEVICE))
        cell.down_proj.weight.copy_(norm_to_scale(down, sd).T.to(DEVICE).contiguous())
    cell.eval()
    for p in cell.parameters(): p.requires_grad = False
    return cell


# ─── Hook setup ───────────────────────────────────────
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


# ─── 生成 ─────────────────────────────────────────────
chat = tok.apply_chat_template([{"role":"user","content":prompt}],
                                tokenize=False, add_generation_prompt=True)
ids = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
L_in = ids.input_ids.shape[1]
print(f"\n[8] Input tokens: {L_in}, max_new={MAX_NEW}, greedy")


def generate(label):
    print(f"\n  ===== {label} =====", flush=True)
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
    print(f"  gen tokens: {len(gen_ids)},  time: {dt:.1f}s,  rate: {len(gen_ids)/dt:.1f} tok/s")
    return text, len(gen_ids), dt


outputs = {}

# 1. baseline
state["cell"] = None; state["alpha"] = 0.0
text, n_tok, dt = generate("BASELINE (no injection)")
out_path = os.path.join(OUT_DIR, "lisa_01_baseline.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(text)
outputs["baseline"] = {"file": out_path, "tokens": n_tok, "time": dt}
print(f"  saved: {out_path}")

# 2. D pool 16
state["cell"] = build_cell(D_gate, D_up, D_down); state["alpha"] = ALPHA
text, n_tok, dt = generate(f"D pool ({len(D_pool)} neurons) @ L{INJECT_LAYER}, α={ALPHA}")
out_path = os.path.join(OUT_DIR, f"lisa_02_Dpool{len(D_pool)}_L{INJECT_LAYER}_a{ALPHA}.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(text)
outputs["d_pool"] = {"file": out_path, "tokens": n_tok, "time": dt, "neurons": len(D_pool)}
print(f"  saved: {out_path}")
del state["cell"]
torch.cuda.empty_cache()

# 3. full pool ~256
state["cell"] = build_cell(F_gate, F_up, F_down); state["alpha"] = ALPHA
text, n_tok, dt = generate(f"FULL pool ({len(full_pool)} neurons) @ L{INJECT_LAYER}, α={ALPHA}")
out_path = os.path.join(OUT_DIR, f"lisa_03_FullPool{len(full_pool)}_L{INJECT_LAYER}_a{ALPHA}.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(text)
outputs["full_pool"] = {"file": out_path, "tokens": n_tok, "time": dt, "neurons": len(full_pool)}
print(f"  saved: {out_path}")

handle.remove()


# ─── Summary ──────────────────────────────────────────
summary_path = os.path.join(OUT_DIR, "lisa_summary.json")
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump({
        "prompt_chars": len(prompt),
        "input_tokens": L_in,
        "max_new": MAX_NEW,
        "inject_layer": INJECT_LAYER,
        "alpha": ALPHA,
        "outputs": outputs,
        "D_pool_neurons": D_pool,
        "full_pool_size": len(full_pool),
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved summary] {summary_path}")


print(f"\n{'='*70}\n  FILES:")
for name, info in outputs.items():
    print(f"  {name:<12s}: {info['file']}  ({info['tokens']} tokens, {info['time']:.1f}s)")
print(f"{'='*70}\n[Done]")
