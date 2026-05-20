"""05_diagnose_activation.py — 验证 AmrCellM 是否真的被调用 + 神经元是否真的激活

对每个测试 prompt:
  1. forward 一次到 generate next token 之前的最后位置
  2. 在 L26 hook 处 capture:
       h_in       = L26 layer 输出 (经过 rms_norm 之前的)
       h_normed   = rms_norm(h_in)
       gate_out   = W_gate_new @ h_normed     [16]  (16 个神经元的 gate 值)
       up_out     = W_up_new @ h_normed       [16]
       neuron_act = SiLU(gate_out) * up_out   [16]  (这是关键 - 16 个神经元的"激活")
       delta      = W_down_new @ neuron_act   [1536]
       h_out      = h_in + α * delta
  3. dump:
       - 16 个神经元的 activation 值
       - ||delta||, ||α * delta||, ||h_in||, 比值
       - delta 投影到 vocab 后的 top-10 token (实际加入残差流的语义方向)
       - h_in 投影 vs h_out 投影对比 (top-10)
  4. 跨 prompt 看哪些神经元在哪些 prompt 上激活强

prompts: 选能定向激活候选的 + baseline
"""
import os, sys, json
sys.stdout.reconfigure(encoding="utf-8")
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
CELL_PT   = r"J:\amr\neuron_transplant\outputs\amrcellm_init.pt"
CAND_JSON = r"J:\amr\neuron_transplant\outputs\candidates_16.json"
OUT_JSON  = r"J:\amr\neuron_transplant\outputs\diagnose_activation.json"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
INJECT_LAYER = 26
ALPHA = 0.5

# Prompts: 8 个定向 (触发某神经元) + 4 个 baseline
PROMPTS = [
    # 定向 (希望激活某个候选神经元)
    ("trig_uk",     "London is the capital of"),                # 期望 #14 UK 激活
    ("trig_aus",    "Sydney is a major city in"),               # 期望 #10 Australia
    ("trig_year",   "今年是 2026 年，去年是"),                   # 期望 #5 Year
    ("trig_num",    "The word 'numeric' refers to"),            # 期望 #6 Numeric
    ("trig_buy",    "I want to buy a"),                         # 期望 #11 Buy
    ("trig_family", "My family consists of"),                   # 期望 #15 Family
    ("trig_table",  "The data is shown in the table:"),         # 期望 #2 Table
    ("trig_nigeria","Nigeria is a country in"),                 # 期望 #1 African
    # baseline (跟候选无关)
    ("base_hello",  "Hello, how are you"),
    ("base_math",   "Two plus two equals"),
    ("base_color",  "The sky is"),
    ("base_zh",     "你好,今天天气"),
]


# ─── AmrCellM ────────────────────────────────────────────────────
class AmrCellM(nn.Module):
    def __init__(self, hidden_dim=1536, intermediate=16):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate, bias=False, dtype=DTYPE)
        self.up_proj   = nn.Linear(hidden_dim, intermediate, bias=False, dtype=DTYPE)
        self.down_proj = nn.Linear(intermediate, hidden_dim, bias=False, dtype=DTYPE)
    def forward_detail(self, x):
        """同 forward 但 expose 中间状态"""
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        silu_gate = F.silu(gate)
        act = silu_gate * up
        delta = self.down_proj(act)
        return {
            "gate": gate, "up": up, "silu_gate": silu_gate,
            "neuron_act": act, "delta": delta,
        }


# ─── Load ─────────────────────────────────────────────────────────
print("[1] Load E2B + AmrCellM...", flush=True)
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_E2B, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager",
)
model.eval()
for p in model.parameters(): p.requires_grad = False

cell_data = torch.load(CELL_PT, map_location=DEVICE, weights_only=False)
N = cell_data["N"]; H = cell_data["H"]
cell = AmrCellM(hidden_dim=H, intermediate=N).to(DEVICE)
cell.load_state_dict(cell_data["state_dict"])
cell.eval()
for p in cell.parameters(): p.requires_grad = False

with open(CAND_JSON, "r", encoding="utf-8") as f:
    candidates = json.load(f)["candidates"]

rms_eps = model.config.text_config.rms_norm_eps
def rms_norm(x):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() / torch.sqrt(var + rms_eps)).to(x.dtype)


# ─── Logit lens 工具 ─────────────────────────────────────────────
text_decoder = model.model.language_model
norm_w = text_decoder.norm.weight.detach().float().to(DEVICE)
lm_head_w = model.lm_head.weight.detach().float().to(DEVICE)

def project_to_vocab(h_cpu):
    """直接 lm_head 投影 (不经 final_norm), 因为我们看的是中间 hidden direction"""
    x = h_cpu.float().to(DEVICE)
    mean_sq = x.pow(2).mean() + rms_eps
    normed = x * (mean_sq ** -0.5) * norm_w
    return (normed @ lm_head_w.t()).cpu()

def project_raw(h_cpu, K=10):
    """直接 vec @ embed^T 看方向上的 top-K (用于 delta 这种 raw direction vector)"""
    x = h_cpu.float().to(DEVICE)
    # lm_head_w = embed.weight (tied),所以等价 x @ embed.T
    logits = (x @ lm_head_w.t()).cpu()
    v, i = logits.topk(K)
    return [(int(idx.item()), tok.decode([idx.item()]), float(val.item())) for val, idx in zip(v, i)]


# ─── Hook with diagnostics ───────────────────────────────────────
captured = {}
def diag_hook(mod, inputs, outputs):
    if isinstance(outputs, tuple):
        h = outputs[0]
    else:
        h = outputs
    # 最后一个 token 位置(下一个 token 预测位置)
    h_last = h[0, -1, :]  # [H]
    h_normed = rms_norm(h_last)
    det = cell.forward_detail(h_normed)
    captured["h_in"]       = h_last.detach().float().cpu()
    captured["h_normed"]   = h_normed.detach().float().cpu()
    captured["gate"]       = det["gate"].detach().float().cpu()
    captured["up"]         = det["up"].detach().float().cpu()
    captured["silu_gate"]  = det["silu_gate"].detach().float().cpu()
    captured["neuron_act"] = det["neuron_act"].detach().float().cpu()
    captured["delta"]      = det["delta"].detach().float().cpu()
    # 真正的 inject (only at last pos for diagnostic — 不影响后续, 我们只看一次 forward)
    if ALPHA != 0.0:
        h_new = h.clone()
        # 对整个序列都注入(像 04 脚本那样)
        all_h_normed = rms_norm(h)              # [1, T, H]
        all_delta    = cell(all_h_normed) if hasattr(cell, 'forward') else cell.forward_detail(all_h_normed)["delta"]
        # cell.forward — 需要补一个
        # 简化:对每个位置都 forward
        all_delta = cell(all_h_normed)
        h_new = h + ALPHA * all_delta
        captured["h_out"] = h_new[0, -1, :].detach().float().cpu()
        if isinstance(outputs, tuple):
            return (h_new,) + outputs[1:]
        return h_new
    captured["h_out"] = h_last.detach().float().cpu()
    return None

# 给 cell 加个 forward (沿用 forward_detail 的 delta)
def _cell_forward(self, x):
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    act = F.silu(gate) * up
    return self.down_proj(act)
cell.forward = _cell_forward.__get__(cell, AmrCellM)


# ─── Run ─────────────────────────────────────────────────────────
target_layer = text_decoder.layers[INJECT_LAYER]
handle = target_layer.register_forward_hook(diag_hook)

print(f"\n[2] Run diagnostics on {len(PROMPTS)} prompts, α={ALPHA}...\n")
all_records = {}
for pname, ptext in PROMPTS:
    chat = tok.apply_chat_template(
        [{"role":"user","content":ptext}],
        tokenize=False, add_generation_prompt=True
    )
    ids = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
    captured.clear()
    with torch.no_grad():
        _ = model(input_ids=ids.input_ids, use_cache=False)

    neuron_act = captured["neuron_act"].tolist()
    delta = captured["delta"]
    h_in  = captured["h_in"]
    h_out = captured["h_out"]
    delta_norm   = delta.norm().item()
    h_in_norm    = h_in.norm().item()
    h_out_norm   = h_out.norm().item()
    alpha_delta_norm = ALPHA * delta_norm
    ratio = alpha_delta_norm / max(h_in_norm, 1e-9)

    delta_topk = project_raw(delta, K=10)
    h_in_top_logits = project_to_vocab(h_in).topk(5)
    h_out_top_logits = project_to_vocab(h_out).topk(5)
    h_in_top   = [(int(i.item()), tok.decode([i.item()]), float(v.item())) for v,i in zip(h_in_top_logits.values, h_in_top_logits.indices)]
    h_out_top  = [(int(i.item()), tok.decode([i.item()]), float(v.item())) for v,i in zip(h_out_top_logits.values, h_out_top_logits.indices)]

    print(f"\n[{pname}]  prompt='{ptext}'")
    print(f"  ||h_in||={h_in_norm:.2f}  ||delta||={delta_norm:.4f}  ||α·delta||={alpha_delta_norm:.4f}  ratio(α·delta/h_in)={ratio:.5f}")
    # 16 个神经元激活, 按 |act| 排序前 8 个
    print(f"  Per-neuron activation (top 8 by |act|):")
    abs_act = [(j, neuron_act[j]) for j in range(N)]
    abs_act.sort(key=lambda x: -abs(x[1]))
    for j, val in abs_act[:8]:
        # 对应 31B 候选神经元的 id 和功能
        c = candidates[j]
        # 简短功能描述
        funcs = {0:"letters", 1:"Nigerian", 2:"Table", 3:"punct", 4:"freq-adv",
                 5:"Year", 6:"Numeric", 7:"punct-zh", 8:"letters", 9:"de/que",
                 10:"Aus→Winter", 11:"Buy", 12:"Humanities→Soc", 13:"Sub→Season",
                 14:"UK/British", 15:"Family"}
        print(f"    [N{j:>2}] act={val:+8.4f}  ←  31B {c['id']:>10s} [{funcs.get(j,'?')}]")
    print(f"  delta direction (top-10 vocab):")
    for tid, t, lg in delta_topk:
        print(f"    {t!r:30s}  logit={lg:+.3f}")
    print(f"  h_in top-5 vocab (before inject):")
    for tid, t, lg in h_in_top:
        print(f"    {t!r:30s}  logit={lg:+.3f}")
    print(f"  h_out top-5 vocab (after inject):")
    for tid, t, lg in h_out_top:
        print(f"    {t!r:30s}  logit={lg:+.3f}")

    all_records[pname] = {
        "prompt": ptext,
        "h_in_norm": h_in_norm, "delta_norm": delta_norm,
        "alpha_delta_norm": alpha_delta_norm,
        "alpha_delta_over_h_in": ratio,
        "neuron_activations": [{"idx":j,"act":float(neuron_act[j])} for j in range(N)],
        "delta_top10": delta_topk,
        "h_in_top5":  h_in_top,
        "h_out_top5": h_out_top,
    }

handle.remove()


# ─── Aggregate neuron activation across prompts ──────────────────
print(f"\n{'='*100}")
print(f"  Per-neuron activation across {len(PROMPTS)} prompts (mean |act| + max |act|)")
print(f"{'='*100}")
print(f"  {'j':>3s}  {'31B id':>10s}  {'function':>20s}  {'mean|act|':>10s}  {'max|act|':>10s}  {'max@prompt':>20s}")
for j in range(N):
    c = candidates[j]
    funcs = {0:"letters", 1:"Nigerian", 2:"Table", 3:"punct", 4:"freq-adv",
             5:"Year", 6:"Numeric", 7:"punct-zh", 8:"letters", 9:"de/que",
             10:"Aus→Winter", 11:"Buy", 12:"Humanities→Soc", 13:"Sub→Season",
             14:"UK/British", 15:"Family"}
    vals = [abs(all_records[p]["neuron_activations"][j]["act"]) for p in [pn for pn,_ in PROMPTS]]
    mean_v = sum(vals)/len(vals)
    max_v  = max(vals)
    max_idx = vals.index(max_v)
    max_p = list(all_records.keys())[max_idx]
    print(f"  {j:>3d}  {c['id']:>10s}  {funcs.get(j,'?'):>20s}  {mean_v:>10.4f}  {max_v:>10.4f}  {max_p:>20s}")


with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "alpha": ALPHA,
        "inject_layer": INJECT_LAYER,
        "records": all_records,
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")
print("[Done]")
