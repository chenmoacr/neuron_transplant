"""44_lit_sweep_v3_LS.py — ACM_v3 LS 在 5 个 lit prompt 上的泛化测试

对每个 prompt 跑 2 条件:
  baseline (无注入)
  ACM_v3 LS α=0.5 (sweet spot, 注入 E2B L11)

总共 5 × 2 = 10 次 generate. 同一个 model 实例, 同一个 cell, 只切换 hook on/off
和 prompt.

输出: J:/amr/neuron_transplant/outputs/acm_v3_ls_lit_sweep/
  lit{N}_baseline.txt
  lit{N}_ACMv3_LS_a0.5.txt
  sweep_summary.json (含每个 prompt 的 tokens / time / first_300 / 关键词统计)
  progress.log (streamer)
"""
import os, sys, json, struct, time, re
sys.stdout.reconfigure(encoding="utf-8")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"J:\amr")
DATA_DIR  = ROOT / "amr_wtf" / "data"
OUT_DIR   = ROOT / "neuron_transplant" / "outputs"
SWEEP_DIR = OUT_DIR / "acm_v3_ls_lit_sweep"
MODEL_31B = ROOT / "models" / "gemma-4-31B-it-resharded"
MODEL_E2B = ROOT / "models" / "gemma-4-E2B-it"
POOL_V3   = OUT_DIR / "acm_v3_depth_pool.json"
PROG_LOG  = SWEEP_DIR / "progress.log"
SUMMARY   = SWEEP_DIR / "sweep_summary.json"

DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
INJECT_LAYER = 11
ALPHA = 0.5
MAX_NEW = 2000
RIDGE_LAMBDA = 1e-2
REP_CHUNK = 20
REP_THRESHOLD = 3

QA_IDS = [1, 2, 3, 4, 5]

# ─── 加载 pool + prompts ───
print(f"[0] Load ACM_v3 depth subpool + 5 lit prompts", flush=True)
pool = json.load(open(POOL_V3, encoding="utf-8"))["subpool"]
print(f"  pool: {len(pool)} neurons", flush=True)
prompts = {}
for i in QA_IDS:
    d = json.load(open(DATA_DIR / f"claudeopusQA0{i}.json", encoding="utf-8"))
    prompts[i] = {"input": d["input"], "ref_output": d["output"],
                  "conclusion_analysis": d.get("conclusion_analysis", {})}
    print(f"  lit0{i}: prompt {len(d['input'])} chars, ref out {len(d['output'])} chars",
          flush=True)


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


# ─── 预计算 LS 映射 Y (一次) ───
print(f"\n[1] 预计算 LS map Y [5376→1536]...", flush=True)
t0 = time.time()
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").float()
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").float()
V = embed_31b.shape[0]; H31 = embed_31b.shape[1]; He = embed_e2b.shape[1]
CHUNK = 32768
X = torch.zeros(H31, He, dtype=torch.float32, device=DEVICE)
G = torch.zeros(He, He, dtype=torch.float32, device=DEVICE)
for i in range(0, V, CHUNK):
    e31 = embed_31b[i:i+CHUNK].to(DEVICE)
    ee  = embed_e2b[i:i+CHUNK].to(DEVICE)
    X += e31.T @ ee
    G += ee.T @ ee
    del e31, ee; torch.cuda.empty_cache()
ridge = G.diag().mean().item() * RIDGE_LAMBDA
G_inv = torch.linalg.inv(G + ridge * torch.eye(He, device=DEVICE, dtype=torch.float32))
Y = X @ G_inv
print(f"  Y {tuple(Y.shape)}, norm={Y.norm().item():.2f}, "
      f"elapsed={time.time()-t0:.1f}s", flush=True)
del embed_31b, embed_e2b, X, G, G_inv
torch.cuda.empty_cache()


# ─── 用 Y 翻译 11 neurons ───
print(f"\n[2] LS-translate {len(pool)} neurons...", flush=True)
by_layer = defaultdict(list)
for i, c in enumerate(pool):
    by_layer[c["layer"]].append((i, c["neuron"]))
gt = torch.zeros(len(pool), He, dtype=torch.float32)
ut = torch.zeros(len(pool), He, dtype=torch.float32)
dt = torch.zeros(len(pool), He, dtype=torch.float32)
for L in sorted(by_layer.keys()):
    items = by_layer[L]
    idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
    Wg = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()
    Wu = raw_read_31b(f"model.language_model.layers.{L}.mlp.up_proj.weight").to(DEVICE).float()
    Wd = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
    gr = Wg.index_select(0, idx)
    ur = Wu.index_select(0, idx)
    dc = Wd.index_select(1, idx).T.contiguous()
    g_e2b = gr @ Y; u_e2b = ur @ Y; d_e2b = dc @ Y
    for k, (fi, _) in enumerate(items):
        gt[fi] = g_e2b[k].cpu(); ut[fi] = u_e2b[k].cpu(); dt[fi] = d_e2b[k].cpu()
    del Wg, Wu, Wd, gr, ur, dc, g_e2b, u_e2b, d_e2b
    torch.cuda.empty_cache()
del Y; torch.cuda.empty_cache()


# ─── Load E2B ───
print(f"\n[3] Load E2B...", flush=True)
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration, StoppingCriteria, StoppingCriteriaList
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
model = Gemma4ForConditionalGeneration.from_pretrained(
    MODEL_E2B, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager", low_cpu_mem_usage=True,
)
for p in model.parameters(): p.requires_grad = False
text_decoder = model.model.language_model


# ─── Build AmrCellMix at L11 ───
ref = text_decoder.layers[INJECT_LAYER]
sg = ref.mlp.gate_proj.weight.detach().float().cpu().norm(dim=1).median().item()
su = ref.mlp.up_proj.weight.detach().float().cpu().norm(dim=1).median().item()
sd = ref.mlp.down_proj.weight.detach().float().cpu().norm(dim=0).median().item()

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

N_pool = len(pool)
cell = AmrCellMix(He, N_pool).to(DEVICE)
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
state = {"alpha": 0.0}    # 0.0 = baseline (effectively off);  ALPHA = injected
def amr_hook(mod, inp, outputs):
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    if state["alpha"] == 0.0:
        return outputs
    h_new = h + state["alpha"] * cell(rms_norm(h))
    return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new
hook = text_decoder.layers[INJECT_LAYER].register_forward_hook(amr_hook)


# ─── Streamer + RepStop ───
class RepetitionStop(StoppingCriteria):
    def __init__(self, chunk_size, threshold, prompt_len):
        self.chunk_size = chunk_size
        self.threshold = threshold
        self.prompt_len = prompt_len
        self.triggered = False
    def __call__(self, input_ids, scores, **kwargs):
        gen = input_ids[0, self.prompt_len:].tolist()
        if len(gen) < self.chunk_size * self.threshold: return False
        last = gen[-self.chunk_size:]
        for i in range(1, self.threshold):
            prev = gen[-(i+1)*self.chunk_size : -i*self.chunk_size]
            if prev != last: return False
        self.triggered = True; return True

class LoggedStreamer:
    def __init__(self, tok, log_path, label, flush_every=50, prompt_len=0):
        self.tok = tok; self.label = label; self.flush_every = flush_every
        self.count = 0; self.t0 = time.time()
        self.f = open(log_path, "a", encoding="utf-8", buffering=1)
        self.f.write(f"\n\n=== [{label}] start {time.strftime('%H:%M:%S')} prompt={prompt_len}t ===\n")
        self.f.flush(); self.first_put = True
    def put(self, value):
        if value.dim() == 0: ids = [value.item()]
        elif value.dim() == 1: ids = value.tolist()
        else: ids = value[0].tolist()
        if self.first_put: self.first_put = False; return
        tid = ids[-1] if isinstance(ids, list) else ids
        text = self.tok.decode([tid], skip_special_tokens=True)
        self.f.write(text); self.count += 1
        if self.count % self.flush_every == 0:
            elapsed = time.time() - self.t0
            self.f.write(f" [{self.count}t {elapsed:.1f}s] ")
            self.f.flush()
    def end(self):
        if self.f.closed: return
        elapsed = time.time() - self.t0
        self.f.write(f"\n=== end [{self.label}] {self.count}t in {elapsed:.1f}s ===\n")
        self.f.close()


# ─── Run sweep ───
PROG_LOG.write_text(f"# lit sweep 5 prompts × 2 conditions, ACM_v3 LS, α={ALPHA}, L{INJECT_LAYER}\n",
                    encoding="utf-8")
eos_ids = [106, 1]
runs = []

def keyword_stats(text):
    """提取若干深度信号关键词的计数."""
    return {
        "score_X_over_10": len(re.findall(r"\d+\s*/\s*10", text)),
        "double_lang_bracket": len(re.findall(r"[一-鿿]+[（(][A-Za-z ]+[）)]", text)),
        "subsection_markers": text.count("#### "),
        "chars": len(text),
        "lines": text.count("\n") + 1,
    }

for qa_id in QA_IDS:
    p = prompts[qa_id]["input"]
    chat = tok.apply_chat_template([{"role":"user","content":p}],
                                    tokenize=False, add_generation_prompt=True)
    ids_in = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
    L_in = ids_in.input_ids.shape[1]

    for cond, alpha in [("baseline", 0.0), ("ACMv3_LS_a0.5", ALPHA)]:
        state["alpha"] = alpha
        label = f"lit{qa_id:02d}_{cond}"
        print(f"\n>>> {label}  (prompt {L_in}t, α={alpha})", flush=True)
        rep = RepetitionStop(REP_CHUNK, REP_THRESHOLD, L_in)
        streamer = LoggedStreamer(tok, PROG_LOG, label, flush_every=50, prompt_len=L_in)
        t0 = time.time()
        try:
            with torch.no_grad():
                out = model.generate(
                    **ids_in, max_new_tokens=MAX_NEW, do_sample=False,
                    eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1,
                    stopping_criteria=StoppingCriteriaList([rep]),
                    streamer=streamer,
                )
            gen_ids = out[0][L_in:].tolist()
            while gen_ids and gen_ids[-1] in eos_ids: gen_ids = gen_ids[:-1]
            text = tok.decode(gen_ids, skip_special_tokens=True)
            dt_gen = time.time() - t0
            stop_reason = "repetition" if rep.triggered else ("max_new" if len(gen_ids) >= MAX_NEW-5 else "eos")
            stats = keyword_stats(text)
            print(f"  {len(gen_ids)}t in {dt_gen:.1f}s, stop={stop_reason}, "
                  f"score_pat={stats['score_X_over_10']}, "
                  f"dual_lang={stats['double_lang_bracket']}, "
                  f"subsec={stats['subsection_markers']}", flush=True)
            out_path = SWEEP_DIR / f"lit{qa_id:02d}_{cond}.txt"
            out_path.write_text(text, encoding="utf-8")
            runs.append({
                "qa_id": qa_id, "condition": cond, "alpha": alpha,
                "prompt_chars": len(p), "prompt_tokens": L_in,
                "gen_tokens": len(gen_ids), "elapsed_s": round(dt_gen, 1),
                "stop_reason": stop_reason, "stats": stats,
                "first_200": text[:200],
                "out_file": str(out_path.name),
            })
        except Exception as e:
            import traceback
            err = traceback.format_exc()
            print(f"  EXCEPTION: {e}\n{err}", flush=True)
            runs.append({"qa_id": qa_id, "condition": cond, "error": str(e)})
            torch.cuda.empty_cache()

hook.remove()

# Save summary
json.dump({
    "config": {"inject_layer": INJECT_LAYER, "alpha": ALPHA, "max_new": MAX_NEW,
               "pool_size": N_pool, "ridge_lambda": RIDGE_LAMBDA},
    "runs": runs,
}, open(SUMMARY, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n[saved] {SUMMARY}", flush=True)


# Print summary table
print("\n\n========== SWEEP SUMMARY ==========", flush=True)
print(f"{'QA':>4} {'cond':<20} {'tok':>6} {'chars':>6} {'lines':>5} {'9/10':>4} "
      f"{'dual_lang':>9} {'subsec':>6}  {'stop':<10}", flush=True)
for r in runs:
    if "error" in r:
        print(f"  lit{r['qa_id']:02d} {r['condition']:<20}  ERROR: {r['error']}", flush=True)
        continue
    s = r["stats"]
    print(f"  lit{r['qa_id']:02d} {r['condition']:<20} {r['gen_tokens']:>6} "
          f"{s['chars']:>6} {s['lines']:>5} {s['score_X_over_10']:>4} "
          f"{s['double_lang_bracket']:>9} {s['subsection_markers']:>6}  "
          f"{r['stop_reason']:<10}", flush=True)
print("\n[Done]")
