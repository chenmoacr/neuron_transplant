"""server_17_multi_qa_forward.py — 对 8 个 QA 各跑一次 31B prefill, 记录每层 MLP mean(abs) 激活

输入: /root/autodl-tmp/qa_data/*.json
输出: /root/autodl-tmp/multi_qa_acts.pt   — dict of {qa_name: [60, 21504] tensor (float32)}
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/root/autodl-tmp/gemma-4-31B-it"
QA_DIR     = "/root/autodl-tmp/qa_data"
OUT        = "/root/autodl-tmp/multi_qa_acts.pt"
DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
L_LO   = 0    # 所有层都收集

# QA 列表: (name, file, input_field, output_field, special)
QAS = [
    ("lit01_lisa",       "claudeopusQA01.json",                       "input", "output"),
    ("lit02_silence",    "claudeopusQA02.json",                       "input", "output"),
    ("lit03_walnut",     "claudeopusQA03.json",                       "input", "output"),
    ("lit04_prison",     "claudeopusQA04.json",                       "input", "output"),
    ("lit05_intervene",  "claudeopusQA05.json",                       "input", "output"),
    ("code_html_gemini", "gemini_3_flash_preview_code_qa_01.json",    "input", "output"),
    ("code_lc_gemini",   "gemini_3_flash_preview_code_qa_02.json",    "input", "output"),
    ("thought_synth_html","synthetic_thought_qa01.json",              "input", "synthetic_thought"),
    ("code_lc_gemma_B",  "gemma_code_GB01.json",                      None,    None),   # special: B[0]
    ("code_lc_gemma_A",  "gemma_code_GB01.json",                      None,    None),   # special: A[0]
]


# ─── Load model ─────────────────────────────────────────
print("[1] Load 31B BF16...", flush=True)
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
print(f"    loaded in {time.time()-t0:.1f}s, n_layers={n_layers}, intermediate={intermediate}")
print(f"    GPU: {torch.cuda.memory_allocated()/1024**3:.1f} GiB")


# ─── Helper: build seq + forward + record per-layer mean abs ───
def build_seq(item, input_field, output_field):
    """通用版,支持 GB01 的特殊结构(A/B)"""
    if input_field is None:
        return None
    msgs = [
        {"role": "user", "content": item[input_field]},
        {"role": "assistant", "content": item[output_field] if output_field in item else item.get("output","")},
    ]
    text = tok.apply_chat_template(msgs, tokenize=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return ids

def build_seq_gb01(qa_data, which):
    item = qa_data[which][0]
    user = item.get("query","")
    assistant = (item.get("cot","") or "") + "\n\n" + (item.get("response","") or "")
    msgs = [{"role":"user","content":user}, {"role":"assistant","content":assistant}]
    text = tok.apply_chat_template(msgs, tokenize=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return ids


def forward_record(input_ids):
    """Forward + hook each layer's MLP intermediate (input to down_proj), record mean(abs)."""
    L = input_ids.shape[0]
    per_layer_means = torch.zeros(n_layers, intermediate)
    handles = []
    for li in range(n_layers):
        def make_hook(li=li):
            def pre(mod, inputs):
                act = inputs[0][0].detach()   # [L, intermediate] bf16
                per_layer_means[li] = act.abs().float().mean(dim=0).cpu()
            return pre
        h = text_decoder.layers[li].mlp.down_proj.register_forward_pre_hook(make_hook())
        handles.append(h)
    with torch.no_grad():
        _ = model(input_ids=input_ids.unsqueeze(0).to(DEVICE), use_cache=False)
    for h in handles: h.remove()
    return per_layer_means


# ─── Run all QAs ────────────────────────────────────────
results = {}
for name, fname, ifld, ofld in QAS:
    path = os.path.join(QA_DIR, fname)
    if not os.path.exists(path):
        print(f"  [SKIP] {name}: file not found")
        continue
    print(f"\n[{name}] loading...", flush=True)
    qa = json.load(open(path, "r", encoding="utf-8"))
    if name == "code_lc_gemma_A":
        ids = build_seq_gb01(qa, "A")
    elif name == "code_lc_gemma_B":
        ids = build_seq_gb01(qa, "B")
    else:
        ids = build_seq(qa, ifld, ofld)
    print(f"  seq_len: {ids.shape[0]} tokens")
    if ids.shape[0] > 8000:
        print(f"  [TRUNCATE] from {ids.shape[0]} to 8000")
        ids = ids[:8000]
    t0 = time.time()
    means = forward_record(ids)
    dt = time.time() - t0
    print(f"  prefill done in {dt:.1f}s, mean abs act range: [{means.min():.3f}, {means.max():.3f}]")
    results[name] = {"means": means, "seq_len": int(ids.shape[0])}

# ─── Save ────────────────────────────────────────────────
torch.save(results, OUT)
print(f"\n[saved] {OUT}")
print(f"\nResults summary:")
for name, r in results.items():
    print(f"  {name:25s}  seq={r['seq_len']:>5d}  mean abs in (0, 0.5): {(r['means']>0.5).sum().item():>6d}/{n_layers*intermediate}")
print("[Done]")
