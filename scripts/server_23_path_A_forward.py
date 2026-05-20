"""server_23_path_A_forward.py — 跑 8 套 QA 的 Path A(31B 自己回答 = low quality reference)

amr_wtf QA 差分协议:
  Path B = 用高质量答案做 teacher-force prefill,记激活
            (已在 multi_qa_acts.pt 里,这次跑的是另一半)
  Path A = 让 31B 用同样 input 自回归生成自己的答案,
            然后 teacher-force 这个自答 prefill 抓激活
            这两步保证 hook 行为跟 Path B 完全对齐(避免 generate 的 KV cache 复杂性)

流程 (per QA):
  1. tokenize input (chat template, add_generation_prompt=True)
  2. greedy generate max_new_tokens 答案 (max ~600 tokens 上限)
  3. 拼接 [input + generated_response],apply chat template assistant turn
  4. teacher-force forward, hook 每层 mlp.down_proj pre-hook → mean(abs) [60, 21504]
  5. 同时也存 generated_text 以便日后查看

输入: /root/autodl-tmp/qa_data/*.json (上传后)
输出: /root/autodl-tmp/path_A_acts.pt
        { qa_name: {means: [60,21504] float32, gen_seq_len, gen_text, full_seq_len} }
      /root/autodl-tmp/path_A_outputs.json  (生成的文本快照便于审阅)
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/root/autodl-tmp/gemma-4-31B-it"
QA_DIR     = "/root/autodl-tmp/qa_data"
OUT_PT     = "/root/autodl-tmp/path_A_acts.pt"
OUT_JSON   = "/root/autodl-tmp/path_A_outputs.json"

DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
MAX_NEW = 600
EOS_IDS = [1, 106]   # Gemma 4 EOS + im_end


# 8 QA 跟 server_17_multi_qa_forward.py 对齐(不要 GB01,它有内置 A/B)
QAS = [
    ("lit01_lisa",       "claudeopusQA01.json",                       "input"),
    ("lit02_silence",    "claudeopusQA02.json",                       "input"),
    ("lit03_walnut",     "claudeopusQA03.json",                       "input"),
    ("lit04_prison",     "claudeopusQA04.json",                       "input"),
    ("lit05_intervene",  "claudeopusQA05.json",                       "input"),
    ("code_html_gemini", "gemini_3_flash_preview_code_qa_01.json",    "input"),
    ("code_lc_gemini",   "gemini_3_flash_preview_code_qa_02.json",    "input"),
    ("thought_synth_html","synthetic_thought_qa01.json",              "input"),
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


# ─── Helpers ────────────────────────────────────────────
def build_user_only(user_text):
    msgs = [{"role": "user", "content": user_text}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    return ids, text

def build_full_assistant(user_text, assistant_text):
    msgs = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
    text = tok.apply_chat_template(msgs, tokenize=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return ids


def forward_record(input_ids):
    """Teacher-force prefill, hook each layer's MLP down_proj pre-hook,
    record per-layer mean(abs) of [L, intermediate]."""
    L = input_ids.shape[0]
    per_layer_means = torch.zeros(n_layers, intermediate)
    handles = []
    for li in range(n_layers):
        def make_hook(li=li):
            def pre(mod, inputs):
                act = inputs[0][0].detach()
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
outputs_log = {}
for name, fname, ifld in QAS:
    path = os.path.join(QA_DIR, fname)
    if not os.path.exists(path):
        print(f"  [SKIP] {name}: file {path} not found")
        continue
    print(f"\n[{name}] loading...", flush=True)
    qa = json.load(open(path, "r", encoding="utf-8"))
    user_text = qa[ifld]
    print(f"    input chars: {len(user_text)}")

    # Step 1: generate model's own answer
    print(f"    [a] generate self-answer (max_new={MAX_NEW})...", flush=True)
    t1 = time.time()
    in_ids, _ = build_user_only(user_text)
    in_ids = in_ids.to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            input_ids=in_ids,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            eos_token_id=EOS_IDS,
            pad_token_id=tok.pad_token_id or 1,
        )
    gen_ids = out[0][in_ids.shape[1]:].tolist()
    # strip trailing EOS
    while gen_ids and gen_ids[-1] in EOS_IDS:
        gen_ids = gen_ids[:-1]
    gen_text = tok.decode(gen_ids, skip_special_tokens=True)
    print(f"        gen_seq_len: {len(gen_ids)} tokens, time: {time.time()-t1:.1f}s")
    print(f"        gen preview: {gen_text[:200]!r}")

    # Step 2: teacher-force prefill with full sequence
    print(f"    [b] teacher-force prefill, hook activations...", flush=True)
    full_ids = build_full_assistant(user_text, gen_text)
    if full_ids.shape[0] > 8000:
        print(f"        [TRUNCATE] full_seq from {full_ids.shape[0]} to 8000")
        full_ids = full_ids[:8000]
    t2 = time.time()
    means = forward_record(full_ids)
    print(f"        full_seq: {full_ids.shape[0]} tokens, prefill: {time.time()-t2:.1f}s")
    print(f"        mean abs range: [{means.min():.4f}, {means.max():.4f}]")

    results[name] = {
        "means": means,
        "gen_seq_len": int(len(gen_ids)),
        "full_seq_len": int(full_ids.shape[0]),
    }
    outputs_log[name] = {
        "input_chars": len(user_text),
        "gen_seq_len": int(len(gen_ids)),
        "full_seq_len": int(full_ids.shape[0]),
        "gen_text": gen_text,
    }
    # incremental save (容灾)
    torch.save(results, OUT_PT)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(outputs_log, f, ensure_ascii=False, indent=2)
    torch.cuda.empty_cache()
    print(f"    [saved partial] {OUT_PT}")


# ─── Final summary ───────────────────────────────────────
print(f"\n[Summary] processed {len(results)} QAs")
for name, r in results.items():
    print(f"  {name:25s}  gen={r['gen_seq_len']:>4d}  full={r['full_seq_len']:>5d}  "
          f"top_act_count(>0.5)={int((r['means']>0.5).sum())}/{n_layers*intermediate}")

print(f"\n[saved final] {OUT_PT}, {OUT_JSON}")
print("[Done]")
