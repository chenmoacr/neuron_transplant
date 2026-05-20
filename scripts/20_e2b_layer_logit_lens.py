"""20_e2b_layer_logit_lens.py — E2B 35 层 logit lens,每层 top-5 vocab,定位"答案凝固层"区间

Prompts(gemma4 chat 格式):
  Q1: 中文事实       — "天空为什么是蓝色的?"   (期待 token: 散射/光/蓝)
  Q2: 英文算术       — "What is 17 plus 28?"   (期待 token: 45)
  Q3: 中文选择       — "请从红、蓝、绿三种颜色中选一个,只说颜色名。" (期待: 红/蓝/绿)
  Q4: 英文事实       — "What is the capital of France?" (期待: Paris)
  Q5: 代码完成       — "Write Python: def is_even(n): return n %"  (期待: 2)

输出: outputs/e2b_logit_lens.json + console table
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = r"J:\amr\models\gemma-4-E2B-it"
OUT   = r"J:\amr\neuron_transplant\outputs\e2b_logit_lens.json"
DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
TOP_K  = 5

PROMPTS = [
    ("zh_fact",  "天空为什么是蓝色的?"),
    ("en_math",  "What is 17 plus 28?"),
    ("zh_pick",  "请从红、蓝、绿三种颜色中选一个,只说颜色名。"),
    ("en_fact",  "What is the capital of France?"),
    ("code_py",  "Write Python: def is_even(n): return n %"),
]


print("[1] Load E2B BF16...", flush=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager",
    low_cpu_mem_usage=True,
)
model.eval()
for p in model.parameters(): p.requires_grad = False
text_decoder = model.model.language_model
n_layers = len(text_decoder.layers)
print(f"    loaded in {time.time()-t0:.1f}s, n_layers={n_layers}")
print(f"    GPU: {torch.cuda.memory_allocated()/1024**3:.1f} GiB")


# logit lens via tied embed:  lm_head ≡ embed_tokens (transposed)
embed_w = model.model.language_model.embed_tokens.weight   # [V, H]  bf16
softcap = float(model.config.text_config.final_logit_softcapping)
print(f"    embed shape: {tuple(embed_w.shape)}, softcap={softcap}")

# Gemma 4 has final RMSNorm before lm_head; replicate it
final_norm = text_decoder.norm
def to_logits(h):
    """h: [H] bf16 -> [V] float logits via norm + lm_head + softcap"""
    h_n = final_norm(h.unsqueeze(0)).squeeze(0)
    logits = (h_n.float() @ embed_w.float().T)
    # softcap = softcap * tanh(logits / softcap)
    logits = softcap * torch.tanh(logits / softcap)
    return logits


# Collect per-layer hidden via output_hidden_states
def run_one(prompt):
    chat = tok.apply_chat_template(
        [{"role":"user","content":prompt}],
        tokenize=False, add_generation_prompt=True
    )
    ids = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
    L_in = ids.input_ids.shape[1]
    with torch.no_grad():
        out = model(**ids, output_hidden_states=True, use_cache=False)
    # out.hidden_states: tuple of (n_layers+1,) tensors [1, L_in, H]
    hs = out.hidden_states
    # Take last token position per layer
    per_layer_top = []
    for li, h in enumerate(hs):
        h_last = h[0, -1]   # [H]
        logits = to_logits(h_last)
        topv, topi = logits.topk(TOP_K)
        toks = [tok.decode([i.item()]) for i in topi]
        per_layer_top.append({
            "layer": li,   # 0 = embed, 1..n_layers = after layer i-1
            "topk_ids":  topi.tolist(),
            "topk_toks": toks,
            "topk_vals": [float(v) for v in topv],
        })
    return chat, L_in, per_layer_top


results = []
for pname, ptext in PROMPTS:
    print(f"\n[2] {pname}: {ptext!r}")
    chat, L_in, per_layer = run_one(ptext)
    print(f"    seq_len={L_in}")
    print(f"    {'L':>3} {'top-5 tokens':<60}")
    for entry in per_layer:
        toks_str = "  ".join(f"{t!r}({v:.1f})" for t,v in zip(entry["topk_toks"], entry["topk_vals"]))
        print(f"    {entry['layer']:>3} {toks_str[:120]}")
    results.append({"name": pname, "prompt": ptext, "seq_len": L_in, "per_layer": per_layer})


with open(OUT, "w", encoding="utf-8") as f:
    json.dump({"n_layers": n_layers, "results": results}, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT}")
print("[Done]")
