"""43_ACM_v3_lstsq_logged.py — ACM_v3 + 最小二乘 mimic + 实时 streamer + 死循环 kill

三件套改进:
  (1) Mimic 桥梁: mean(top-K) → 最小二乘 (vocab-score-preserving)
      数学: 找 v ∈ R^1536 使 v @ E_e2b.T ≈ W_31b @ E_31b.T 在 262144 token 上最小化
      闭式解: v = W_31b @ Y, 其中 Y = E_31b.T @ E_e2b @ inv(E_e2b.T @ E_e2b + λI)
      Y 是 [5376, 1536] 一次性预计算的通用映射, 可对任意 31B 权重向量复用.
  (2) 实时 streamer: 每生成 1 token 即写入进度日志 (含时间戳/速率/累计 token)
      用户可 tail -f 实时观察 GPU 在生成什么.
  (3) 死循环检测: 最后 20 个 token 连续重复 3 次 → kill generate.
      max_new=3000 兜底.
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
POOL_V3   = OUT_DIR / "acm_v3_depth_pool.json"
PROG_LOG  = OUT_DIR / "lisa_08_progress.log"   # tail -f 这个文件实时观察

DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
INJECT_LAYER = 11
ALPHAS = [0.3, 0.5, 1.0, 2.0]
MAX_NEW = 3000
RIDGE_LAMBDA = 1e-2   # ridge regularization

# Repetition stop config
REP_CHUNK = 20
REP_THRESHOLD = 3

# ─── 加载 pool ───
print(f"[0] Load ACM_v3 depth subpool", flush=True)
pool = json.load(open(POOL_V3, encoding="utf-8"))["subpool"]
print(f"  pool: {len(pool)} neurons", flush=True)

# ─── 加载 prompt ───
qa = json.load(open(QA_FILE, encoding="utf-8"))
prompt = qa["input"]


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


# ─── 预计算 Y = E_31b.T @ E_e2b @ inv(E_e2b.T @ E_e2b + λI) ───
print(f"\n[1] 预计算 LS 映射 Y [5376, 1536] (一次性, 缓存复用)...", flush=True)
t0 = time.time()
# 用 FP32 算保精度. embed 加载到 CPU 然后分 chunk 上 GPU 算
print("  loading embed_31b...", flush=True)
embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").float()  # [vocab, 5376] on CPU
print(f"  embed_31b: {tuple(embed_31b.shape)} {embed_31b.dtype}", flush=True)
print("  loading embed_e2b...", flush=True)
embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").float()  # [vocab, 1536] on CPU
print(f"  embed_e2b: {tuple(embed_e2b.shape)} {embed_e2b.dtype}", flush=True)

V = embed_31b.shape[0]
H31 = embed_31b.shape[1]   # 5376
He = embed_e2b.shape[1]    # 1536
print(f"  V={V}  H_31b={H31}  H_e2b={He}", flush=True)

# X = E_31b.T @ E_e2b  shape [H31, He]
# 分 chunk over vocab 算 (避免 ~3GB 临时 tensor on GPU)
print(f"  computing X = E_31b.T @ E_e2b in chunks...", flush=True)
CHUNK = 32768
X = torch.zeros(H31, He, dtype=torch.float32, device=DEVICE)
for i in range(0, V, CHUNK):
    e31 = embed_31b[i:i+CHUNK].to(DEVICE)        # [c, H31]
    ee = embed_e2b[i:i+CHUNK].to(DEVICE)         # [c, He]
    X += e31.T @ ee
    del e31, ee
    torch.cuda.empty_cache()
print(f"  X shape={tuple(X.shape)}, norm={X.norm().item():.2f}", flush=True)

# G = E_e2b.T @ E_e2b  shape [He, He]
print(f"  computing G = E_e2b.T @ E_e2b...", flush=True)
G = torch.zeros(He, He, dtype=torch.float32, device=DEVICE)
for i in range(0, V, CHUNK):
    ee = embed_e2b[i:i+CHUNK].to(DEVICE)
    G += ee.T @ ee
    del ee
    torch.cuda.empty_cache()
print(f"  G shape={tuple(G.shape)}, diag mean={G.diag().mean().item():.4f}", flush=True)

# ridge λ = mean(diag(G)) * RIDGE_LAMBDA
ridge = G.diag().mean().item() * RIDGE_LAMBDA
print(f"  ridge λ = {ridge:.4f}", flush=True)
G_inv = torch.linalg.inv(G + ridge * torch.eye(He, device=DEVICE, dtype=torch.float32))

# Y = X @ G_inv  shape [H31, He]
Y = X @ G_inv  # [5376, 1536]
print(f"  Y shape={tuple(Y.shape)}, norm={Y.norm().item():.2f}, "
      f"elapsed={time.time()-t0:.1f}s", flush=True)

del embed_31b, embed_e2b, X, G, G_inv
torch.cuda.empty_cache()


# ─── 用 Y 翻译 ACM_v3 池子的三 arm 权重 ───
print(f"\n[2] LS-translate {len(pool)} neurons via Y...", flush=True)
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
    # gate/up: weight row [I, H], 取 idx [N, H]
    gr = Wg.index_select(0, idx)     # [N, H31]
    ur = Wu.index_select(0, idx)
    # down: weight col [H, I], 取 idx [H, N], 转 [N, H]
    dc = Wd.index_select(1, idx).T.contiguous()
    # LS translate via Y [H31, He]
    g_e2b = gr @ Y   # [N, He]
    u_e2b = ur @ Y
    d_e2b = dc @ Y
    for k, (fi, _) in enumerate(items):
        gt[fi] = g_e2b[k].cpu()
        ut[fi] = u_e2b[k].cpu()
        dt[fi] = d_e2b[k].cpu()
    del Wg, Wu, Wd, gr, ur, dc, g_e2b, u_e2b, d_e2b
    torch.cuda.empty_cache()
    print(f"  L{L}: LS-translated {len(items)} neurons", flush=True)

del Y
torch.cuda.empty_cache()

# Diagnostic: LS vs mean-bridge norm
print(f"\n  LS bridge: gt avg ||v||={gt.norm(dim=1).mean():.4f}  "
      f"ut={ut.norm(dim=1).mean():.4f}  dt={dt.norm(dim=1).mean():.4f}", flush=True)


# ─── 加载 E2B ───
print(f"\n[3] Load E2B...", flush=True)
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration, StoppingCriteria, StoppingCriteriaList
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
model = Gemma4ForConditionalGeneration.from_pretrained(
    MODEL_E2B, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager",
    low_cpu_mem_usage=True,
)
for p in model.parameters(): p.requires_grad = False
text_decoder = model.model.language_model


# ─── 构造 AmrCellMix (用 LS-translated weights) ───
print(f"\n[4] Build AmrCellMix L{INJECT_LAYER}...", flush=True)
ref = text_decoder.layers[INJECT_LAYER]
sg = ref.mlp.gate_proj.weight.detach().float().cpu().norm(dim=1).median().item()
su = ref.mlp.up_proj.weight.detach().float().cpu().norm(dim=1).median().item()
sd = ref.mlp.down_proj.weight.detach().float().cpu().norm(dim=0).median().item()
print(f"  E2B L{INJECT_LAYER} target norms: gate={sg:.3f} up={su:.3f} down={sd:.3f}", flush=True)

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

state = {"alpha": 1.0}
def amr_hook(mod, inp, outputs):
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    h_new = h + state["alpha"] * cell(rms_norm(h))
    return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new


# ─── 死循环 + streamer ───
class RepetitionStop(StoppingCriteria):
    def __init__(self, chunk_size, threshold, prompt_len):
        self.chunk_size = chunk_size
        self.threshold = threshold
        self.prompt_len = prompt_len
        self.triggered = False
    def __call__(self, input_ids, scores, **kwargs):
        gen = input_ids[0, self.prompt_len:].tolist()
        if len(gen) < self.chunk_size * self.threshold:
            return False
        last = gen[-self.chunk_size:]
        for i in range(1, self.threshold):
            prev = gen[-(i+1)*self.chunk_size : -i*self.chunk_size]
            if prev != last:
                return False
        self.triggered = True
        return True

class LoggedStreamer:
    """每个 token 写入 progress log, 含时间戳/速率."""
    def __init__(self, tok, log_path, label, flush_every=20, prompt_len=0):
        self.tok = tok
        self.log_path = log_path
        self.label = label
        self.flush_every = flush_every
        self.prompt_len = prompt_len
        self.count = 0
        self.t0 = time.time()
        self.f = open(log_path, "a", encoding="utf-8", buffering=1)
        self.f.write(f"\n\n=== [{label}] start {time.strftime('%H:%M:%S')} prompt_len={prompt_len} ===\n")
        self.f.flush()
        self.first_put = True
    def put(self, value):
        # HF passes prompt ids first, then 1-token tensors per generate step
        if value.dim() == 0:
            ids = [value.item()]
        elif value.dim() == 1:
            ids = value.tolist()
        else:
            ids = value[0].tolist()
        # skip the prompt tokens chunk (first put)
        if self.first_put:
            self.first_put = False
            return
        # decode this single token
        tid = ids[-1] if isinstance(ids, list) else ids
        text = self.tok.decode([tid], skip_special_tokens=True)
        self.f.write(text)
        self.count += 1
        if self.count % self.flush_every == 0:
            elapsed = time.time() - self.t0
            self.f.write(f"  [{self.count}t, {elapsed:.1f}s, {self.count/elapsed:.2f}t/s]\n")
            self.f.flush()
    def end(self):
        if self.f.closed:
            return  # 幂等: HF generate 内部已调过 end
        elapsed = time.time() - self.t0
        self.f.write(f"\n=== end [{self.label}] {self.count}t in {elapsed:.1f}s ===\n")
        self.f.close()


# ─── α-sweep ───
hook = text_decoder.layers[INJECT_LAYER].register_forward_hook(amr_hook)

chat = tok.apply_chat_template([{"role":"user","content":prompt}],
                                tokenize=False, add_generation_prompt=True)
ids_in = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
L_in = ids_in.input_ids.shape[1]
eos_ids = [106, 1]

# Reset progress log
with open(PROG_LOG, "w", encoding="utf-8") as f:
    f.write(f"# ACM_v3 LS-translate run, prompt_len={L_in}, max_new={MAX_NEW}\n")

results = []
for alpha in ALPHAS:
    state["alpha"] = alpha
    label = f"a={alpha}"
    print(f"\n[5.α={alpha}] Generate (max_new={MAX_NEW}, rep_stop {REP_CHUNK}×{REP_THRESHOLD})...",
          flush=True)
    try:
        rep = RepetitionStop(REP_CHUNK, REP_THRESHOLD, L_in)
        streamer = LoggedStreamer(tok, PROG_LOG, label, flush_every=20, prompt_len=L_in)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                **ids_in, max_new_tokens=MAX_NEW, do_sample=False,
                eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1,
                stopping_criteria=StoppingCriteriaList([rep]),
                streamer=streamer,
            )
        # 不再外部调 streamer.end() - HF generate 内部已经调过
        gen_ids = out[0][L_in:].tolist()
        # strip trailing eos
        while gen_ids and gen_ids[-1] in eos_ids:
            gen_ids = gen_ids[:-1]
        text = tok.decode(gen_ids, skip_special_tokens=True)
        dt_gen = time.time() - t0
        stop_reason = "repetition" if rep.triggered else ("max_new" if len(gen_ids) >= MAX_NEW - 5 else "eos")
        print(f"  α={alpha}: {len(gen_ids)}t in {dt_gen:.1f}s, stop={stop_reason}", flush=True)
        print(f"  first 200: {text[:200]}", flush=True)

        out_path = OUT_DIR / f"lisa_08_ACMv3_LS_L{INJECT_LAYER}_a{alpha}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        results.append({"alpha": alpha, "gen_tokens": len(gen_ids),
                        "elapsed_s": round(dt_gen, 1),
                        "stop_reason": stop_reason,
                        "first_200": text[:200],
                        "out_file": str(out_path)})
    except Exception as e:
        import traceback
        err = traceback.format_exc()
        print(f"  α={alpha}: EXCEPTION {type(e).__name__}: {e}", flush=True)
        print(err, flush=True)
        results.append({"alpha": alpha, "error": str(e), "trace": err})
        # 清理 hook 后再继续, 防止 hook 累积
        torch.cuda.empty_cache()

hook.remove()

# meta
json.dump({
    "N_pool": N_pool, "inject_layer": INJECT_LAYER, "alphas": ALPHAS,
    "input_tokens": L_in, "max_new": MAX_NEW,
    "rep_stop": {"chunk": REP_CHUNK, "threshold": REP_THRESHOLD},
    "ridge_lambda": RIDGE_LAMBDA,
    "mimic_method": "least_squares (vocab-score-preserving via Y=E31.T@Ee@inv(Ee.T@Ee+λI))",
    "runs": results,
}, open(OUT_DIR / "lisa_08_acmv3_ls_summary.json", "w", encoding="utf-8"),
   ensure_ascii=False, indent=2)
print(f"\n[saved summary]")
print("\n[Done]")
