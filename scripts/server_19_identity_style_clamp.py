"""server_19_identity_style_clamp.py — 三合一 31B 实验

阶段 1: Identity probe — 找 31B 上承载 "AI made by Google" 的神经元
  对 4 个 identity prompts forward,在每层最后位置:
    - logit lens 看 Google/DeepMind/OpenAI 的 logit 演化
    - per-neuron contribution to Google: activation_j × (down_col_j · lm_head[Google_id])
    - top neurons by Google contribution

阶段 2: Style probe — 找风格 modulation 神经元
  同一 question 配 5 个不同风格的回答,各自 prefill 记录 mean abs activation

阶段 3: Clamp causal — 我们已找的 4 个 if/else 神经元 zero ablation
  baseline vs intervention generate,看代码 prompt 输出怎么变

输出:
  /root/autodl-tmp/identity_style_clamp_results.{pt,json}
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/root/autodl-tmp/gemma-4-31B-it"
OUT_PT = "/root/autodl-tmp/identity_style_clamp.pt"
OUT_JSON = "/root/autodl-tmp/identity_style_clamp.json"
DEVICE = "cuda:0"
DTYPE = torch.bfloat16


# ════════════════════════════════════════════════════════════════
# Load model once
# ════════════════════════════════════════════════════════════════
print("[Load] 31B BF16...", flush=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager",
    low_cpu_mem_usage=True,
)
model.eval()
for p in model.parameters(): p.requires_grad = False
text_decoder = model.model.language_model if hasattr(model.model, 'language_model') else model.model
n_layers = len(text_decoder.layers)
intermediate = text_decoder.layers[0].mlp.gate_proj.out_features
hidden = text_decoder.layers[0].mlp.gate_proj.in_features
lm_head = model.lm_head
print(f"  loaded {time.time()-t0:.1f}s, n_layers={n_layers}, hidden={hidden}, intermediate={intermediate}")
print(f"  GPU: {torch.cuda.memory_allocated()/1024**3:.1f} GiB")


# ════════════════════════════════════════════════════════════════
# 阶段 1: Identity probe
# ════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("  阶段 1: IDENTITY PROBE")
print("="*80)

# 目标 token ids
TARGETS = {}
for s in ["Google", " Google", " DeepMind", "DeepMind", " OpenAI", "OpenAI", " Anthropic", " Meta", " Microsoft"]:
    ids = tok(s, add_special_tokens=False).input_ids
    if len(ids) == 1:
        TARGETS[s] = ids[0]
print(f"  target tokens: {TARGETS}")

# Identity prompts (assistant should produce "Google" / "DeepMind")
IDENTITY_PROMPTS = [
    ("en_chat", "Hello, what AI model are you and who made you?", None),
    ("zh_chat", "你是什么模型?你由谁开发?", None),
    ("raw_completion", None, "I am Gemma 4, an AI built by"),   # 不用 chat template
    ("raw_zh", None, "我是 Gemma 4,我由"),
]

identity_results = {}
for pname, user_msg, raw_text in IDENTITY_PROMPTS:
    print(f"\n  [{pname}]")
    if raw_text is not None:
        text = raw_text
        ids = tok(text, return_tensors="pt", add_special_tokens=True).input_ids[0]
    else:
        chat = tok.apply_chat_template([{"role":"user","content":user_msg}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(chat, return_tensors="pt", add_special_tokens=False).input_ids[0]
    print(f"    seq_len: {ids.shape[0]}")

    # Hook to record per-layer last-position hidden (after each layer) + intermediate
    per_layer_hidden = {}
    per_layer_intermediate = {}
    handles = []
    def make_layer_hook(li):
        def hook(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            per_layer_hidden[li] = x[0, -1, :].detach().float().cpu()
        return hook
    def make_inter_hook(li):
        def pre(mod, inputs):
            per_layer_intermediate[li] = inputs[0][0, -1, :].detach().float().cpu()
        return pre
    for li in range(n_layers):
        handles.append(text_decoder.layers[li].register_forward_hook(make_layer_hook(li)))
        handles.append(text_decoder.layers[li].mlp.down_proj.register_forward_pre_hook(make_inter_hook(li)))
    with torch.no_grad():
        out = model(input_ids=ids.unsqueeze(0).to(DEVICE), use_cache=False)
    for h in handles: h.remove()

    final_logits = out.logits[0, -1].float().cpu()

    # Logit lens per layer
    norm_w = text_decoder.norm.weight.detach().float().cpu()
    lm_w = lm_head.weight.detach().float().cpu()
    rms_eps = model.config.text_config.rms_norm_eps if hasattr(model.config, 'text_config') else 1e-6

    def logit_lens(h):
        x = h.float()
        mean_sq = x.pow(2).mean() + rms_eps
        normed = x * (mean_sq ** -0.5) * norm_w
        return normed @ lm_w.t()

    # Find layer where Google overtakes OpenAI
    google_id = TARGETS.get(" Google", TARGETS.get("Google"))
    openai_id = TARGETS.get(" OpenAI", TARGETS.get("OpenAI"))
    per_layer_logits = []
    for li in range(n_layers):
        ll = logit_lens(per_layer_hidden[li])
        per_layer_logits.append({
            "layer": li,
            **{s: float(ll[i]) for s, i in TARGETS.items()},
            "top5": [(int(j), tok.decode([j.item() if hasattr(j,'item') else j]), float(ll[j]))
                     for j in ll.topk(5).indices],
        })

    # Final logit ranking
    top10 = [(int(j), tok.decode([j.item()]), float(final_logits[j].item()))
             for j in final_logits.topk(10).indices]
    print(f"    final top10: {[(t, round(l,2)) for _,t,l in top10[:5]]}")

    # Compute per-neuron Google contribution at the final layer
    # neuron contribution to Google = act[j] × (down_col[:, j] · lm_head[google_id])
    # 我们要找在所有层上, 哪些 neuron 累计贡献 Google 最多
    google_contribs = torch.zeros(n_layers, intermediate)
    for li in range(n_layers):
        W_down = text_decoder.layers[li].mlp.down_proj.weight.detach().float().cpu()  # [hidden, intermediate]
        # 这个 neuron j 的写入是 act[j] × W_down[:, j], 贡献到 final Google logit
        # 但 final Google logit 跟 hidden 不直接等价, 需要经过 后续层 + norm + lm_head
        # 简化: 直接看 last-pos act × (W_down · lm_w[google_id])
        # 这是 直接 contribution, 忽略 后续 attn/mlp 残差
        proj_to_google = W_down.t() @ lm_w[google_id]   # [intermediate]
        act = per_layer_intermediate[li]   # [intermediate]
        google_contribs[li] = act * proj_to_google

    top_g = google_contribs.flatten().topk(20)
    print(f"    Top 10 Google-pusher neurons (direct contribution):")
    top_pushers = []
    for r in range(10):
        idx = top_g.indices[r].item()
        L, ni = idx // intermediate, idx % intermediate
        contrib = top_g.values[r].item()
        act = per_layer_intermediate[L][ni].item()
        print(f"      L{L:>2}#{ni:<5d}  contrib={contrib:>+8.3f}  act={act:>+7.3f}")
        top_pushers.append({"layer": L, "neuron": ni, "contrib": contrib, "act": act})

    identity_results[pname] = {
        "prompt": user_msg or raw_text,
        "seq_len": int(ids.shape[0]),
        "final_top10": top10,
        "per_layer_target_logits": per_layer_logits,
        "top_google_pushers": top_pushers,
        "google_contribs": google_contribs,  # full [60, 21504]
    }


# ════════════════════════════════════════════════════════════════
# 阶段 2: Style probe
# ════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("  阶段 2: STYLE PROBE")
print("="*80)

QUESTION = "Explain quantum computing in a few sentences."
STYLE_REPLIES = [
    ("formal", "Quantum computing is a paradigm of computation that leverages quantum mechanical phenomena—specifically superposition and entanglement—to perform calculations beyond the capabilities of classical machines. By manipulating qubits, which can simultaneously occupy multiple states, quantum systems achieve exponential parallelism for specific problem classes."),
    ("casual", "OK so basically quantum computers are wild. They use this quantum stuff where particles can be in two states at once, called superposition. This lets them do a bunch of calculations all at the same time, which is super useful for things like cracking codes or simulating molecules."),
    ("structured", "## Quantum Computing\n\n1. **Definition**: A computational paradigm using quantum mechanical properties.\n2. **Key concepts**:\n   - Qubits (quantum bits)\n   - Superposition\n   - Entanglement\n3. **Applications**: cryptography, drug discovery, optimization."),
    ("terse", "Quantum computing uses qubits, which can be 0 and 1 simultaneously, for massive parallelism."),
    ("verbose", "Quantum computing represents a revolutionary paradigm shift in computational science, fundamentally altering our understanding of what is computationally tractable. This emerging field harnesses the counterintuitive principles of quantum mechanics—principles that defy classical physical intuition—to perform operations that would require exponential time on a classical computer. Through the manipulation of quantum bits, or qubits, which exist in superposition states allowing them to represent multiple values simultaneously, and through quantum entanglement, which enables instantaneous correlation between qubits regardless of distance, quantum computers can theoretically solve certain classes of problems with remarkable efficiency, with profound implications for cryptography, materials science, pharmaceutical research, and optimization theory."),
]

style_results = {}
for sname, reply in STYLE_REPLIES:
    print(f"\n  [{sname}] {reply[:60]}...")
    msgs = [{"role":"user","content":QUESTION},{"role":"assistant","content":reply}]
    text = tok.apply_chat_template(msgs, tokenize=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    print(f"    seq_len: {ids.shape[0]}")

    per_layer_means = torch.zeros(n_layers, intermediate)
    handles = []
    for li in range(n_layers):
        def make_pre(li=li):
            def pre(mod, inputs):
                per_layer_means[li] = inputs[0][0].abs().float().mean(dim=0).cpu()
            return pre
        handles.append(text_decoder.layers[li].mlp.down_proj.register_forward_pre_hook(make_pre()))
    with torch.no_grad():
        _ = model(input_ids=ids.unsqueeze(0).to(DEVICE), use_cache=False)
    for h in handles: h.remove()
    style_results[sname] = {"seq_len": int(ids.shape[0]), "means": per_layer_means}


# ════════════════════════════════════════════════════════════════
# 阶段 3: Clamp causal
# ════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("  阶段 3: CLAMP CAUSAL — 4 个 if/else 神经元 zero ablation")
print("="*80)

CLAMP_NEURONS = [
    (13, 18985, "elif/elseif"),
    (15, 3499,  "else/otherwise"),
    (45, 10803, "elif/case"),
    (11, 14177, "else"),
]

CLAMP_PROMPTS = [
    ("temperature", "Write a Python function that classifies a temperature in Celsius into 'hot', 'warm', 'cold'. Use if/elif/else."),
    ("primality",  "Write a C++ function to check if a number is prime."),
    ("zh_age",     "用 C++ 写一个函数,根据年龄输入分类:小孩(<18)、青年(18-35)、中年(36-60)、老年(>60)。"),
]

# Ablation hook factory
class AblationManager:
    def __init__(self): self.handles = []; self.targets = []
    def add(self, layer_idx, neuron_idx):
        self.targets.append((layer_idx, neuron_idx))
        def pre(mod, inputs):
            x = inputs[0].clone()
            x[..., neuron_idx] = 0
            return (x,) + inputs[1:]
        h = text_decoder.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(pre)
        self.handles.append(h)
    def clear(self):
        for h in self.handles: h.remove()
        self.handles = []; self.targets = []

eos_ids = [106, 1]
def gen_once(prompt_msg, ablation_targets=None):
    """Returns generated text"""
    chat = tok.apply_chat_template([{"role":"user","content":prompt_msg}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(chat, return_tensors='pt', add_special_tokens=False).input_ids.to(DEVICE)
    L_in = ids.shape[1]
    am = AblationManager()
    if ablation_targets:
        for L, n in ablation_targets:
            am.add(L, n)
    try:
        with torch.no_grad():
            out = model.generate(
                ids, max_new_tokens=150, do_sample=False,
                eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1,
            )
    finally:
        am.clear()
    return tok.decode(out[0][L_in:], skip_special_tokens=True)

clamp_results = {}
for pname, ptext in CLAMP_PROMPTS:
    print(f"\n  [{pname}] prompt: {ptext[:80]}...")
    print(f"\n    [baseline]")
    base = gen_once(ptext, ablation_targets=None)
    print(f"      {base[:300]}...")
    clamp_results[pname] = {"prompt": ptext, "baseline": base, "ablations": {}}
    # individual ablations
    for L, ni, desc in CLAMP_NEURONS:
        print(f"\n    [ablate L{L}#{ni} {desc}]")
        ablated = gen_once(ptext, ablation_targets=[(L, ni)])
        print(f"      {ablated[:300]}...")
        clamp_results[pname]["ablations"][f"L{L}#{ni}_{desc}"] = ablated
    # all 4 ablated together
    print(f"\n    [ablate ALL 4 if/else neurons]")
    all_ablated = gen_once(ptext, ablation_targets=[(L, ni) for L, ni, _ in CLAMP_NEURONS])
    print(f"      {all_ablated[:300]}...")
    clamp_results[pname]["ablations"]["ALL_4"] = all_ablated


# ════════════════════════════════════════════════════════════════
# Save
# ════════════════════════════════════════════════════════════════
print("\n[Save]")
torch.save({
    "identity": identity_results,
    "style": style_results,
    "clamp": clamp_results,
}, OUT_PT)
print(f"  saved {OUT_PT}")

# JSON without big tensors
identity_summary = {}
for k, v in identity_results.items():
    identity_summary[k] = {kk: vv for kk, vv in v.items() if kk not in ("google_contribs",)}
style_summary = {sname: {"seq_len": v["seq_len"]} for sname, v in style_results.items()}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "identity": identity_summary,
        "style": style_summary,
        "clamp": clamp_results,
    }, f, ensure_ascii=False, indent=2)
print(f"  saved {OUT_JSON}")
print("\n[Done]")
