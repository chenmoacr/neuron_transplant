"""server_26_per_token_capture.py — 抓 3 个短 QA 完整 per-token 神经链路数据

3 个 QA:
  code_html_gemini, code_lc_gemini, thought_synth_html (full_seq ~650)
每个跑 path A (31B 自答) + path B (高质量 teacher-force)
每个 forward 收集:
  - mlp_intermediate: [60 layers, seq_len, 21504]  bf16  (SwiGLU 中间激活, ≈神经元 "fire")
  - hidden_states:    [61 layers, seq_len, 5376]   bf16  (61 = 1 embed + 60 layer 输出, 残差流轨迹)
  - input_ids, gen_token_start, gen_text

输出: 3 个 pt 文件,每个 ~3GB
  /root/autodl-tmp/chain_code_html_gemini.pt
  /root/autodl-tmp/chain_code_lc_gemini.pt
  /root/autodl-tmp/chain_thought_synth_html.pt
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/root/autodl-tmp/gemma-4-31B-it"
QA_DIR     = "/root/autodl-tmp/qa_data"
OUT_DIR    = "/root/autodl-tmp"

DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
MAX_NEW = 600
EOS_IDS = [1, 106]

QAS = [
    ("code_html_gemini", "gemini_3_flash_preview_code_qa_01.json",    "input", "output"),
    ("code_lc_gemini",   "gemini_3_flash_preview_code_qa_02.json",    "input", "output"),
    ("thought_synth_html","synthetic_thought_qa01.json",              "input", "synthetic_thought"),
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
hidden = text_decoder.layers[0].mlp.gate_proj.in_features
print(f"    loaded in {time.time()-t0:.1f}s, n_layers={n_layers}, hidden={hidden}, intermediate={intermediate}")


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


def forward_record_full(input_ids):
    """Teacher-force prefill, hook per-layer MLP intermediate + capture hidden_states.
    Returns:
      mlp_inter:  [n_layers, seq_len, intermediate]  bf16  CPU
      hidden:     [n_layers+1, seq_len, hidden]      bf16  CPU
    """
    L = input_ids.shape[0]
    mlp_buf = [None] * n_layers   # filled by hooks
    handles = []
    for li in range(n_layers):
        def make_hook(li=li):
            def pre(mod, inputs):
                # inputs[0]: [1, L, intermediate]  bf16 GPU
                mlp_buf[li] = inputs[0][0].detach().to(torch.bfloat16).cpu()
            return pre
        h = text_decoder.layers[li].mlp.down_proj.register_forward_pre_hook(make_hook())
        handles.append(h)
    with torch.no_grad():
        out = model(input_ids=input_ids.unsqueeze(0).to(DEVICE), use_cache=False,
                    output_hidden_states=True)
    for h in handles: h.remove()
    # hidden_states: tuple of (n_layers+1,) of [1, L, hidden]
    hs = torch.stack([h[0].detach().to(torch.bfloat16).cpu() for h in out.hidden_states], dim=0)
    mlp_stack = torch.stack(mlp_buf, dim=0)   # [n_layers, L, intermediate]
    return mlp_stack, hs


# ─── Per-QA processing ──────────────────────────────────
manifest = {}

for name, fname, ifld, ofld in QAS:
    path = os.path.join(QA_DIR, fname)
    if not os.path.exists(path):
        print(f"  [SKIP] {name}: file not found {path}")
        continue
    print(f"\n[{name}] loading...", flush=True)
    qa = json.load(open(path, "r", encoding="utf-8"))
    user_text = qa[ifld]
    high_q_text = qa[ofld] if ofld in qa else qa.get("output", "")
    print(f"    user chars: {len(user_text)}, high_q chars: {len(high_q_text)}")

    result = {}

    # ─── Path B: teacher-force on high-quality answer ─────
    print(f"  [B] teacher-force high-quality answer...", flush=True)
    t1 = time.time()
    full_ids_B = build_full_assistant(user_text, high_q_text)
    if full_ids_B.shape[0] > 8000:
        print(f"      [TRUNCATE B] {full_ids_B.shape[0]} → 8000")
        full_ids_B = full_ids_B[:8000]
    mlp_B, hs_B = forward_record_full(full_ids_B)
    print(f"      seq_len={full_ids_B.shape[0]}, time={time.time()-t1:.1f}s, "
          f"mlp.shape={tuple(mlp_B.shape)}, hs.shape={tuple(hs_B.shape)}")
    result["path_B"] = {
        "mlp_intermediate": mlp_B,
        "hidden_states": hs_B,
        "input_ids": full_ids_B.tolist(),
        "user_text_chars": len(user_text),
        "high_q_chars": len(high_q_text),
        "gen_token_start": -1,   # no gen, all teacher-forced
    }

    # ─── Path A: generate self-answer then teacher-force prefill ─────
    print(f"  [A] generate self-answer...", flush=True)
    t2 = time.time()
    in_ids, _ = build_user_only(user_text)
    in_ids = in_ids.to(DEVICE)
    in_len = in_ids.shape[1]
    with torch.no_grad():
        out = model.generate(
            input_ids=in_ids,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            eos_token_id=EOS_IDS,
            pad_token_id=tok.pad_token_id or 1,
        )
    gen_ids = out[0][in_len:].tolist()
    while gen_ids and gen_ids[-1] in EOS_IDS:
        gen_ids = gen_ids[:-1]
    gen_text = tok.decode(gen_ids, skip_special_tokens=True)
    print(f"      gen_seq_len={len(gen_ids)}, gen_time={time.time()-t2:.1f}s")
    print(f"      gen preview: {gen_text[:150]!r}")

    print(f"  [A] teacher-force self-answer prefill...", flush=True)
    t3 = time.time()
    full_ids_A = build_full_assistant(user_text, gen_text)
    if full_ids_A.shape[0] > 8000:
        print(f"      [TRUNCATE A] {full_ids_A.shape[0]} → 8000")
        full_ids_A = full_ids_A[:8000]
    mlp_A, hs_A = forward_record_full(full_ids_A)
    print(f"      seq_len={full_ids_A.shape[0]}, time={time.time()-t3:.1f}s, "
          f"mlp.shape={tuple(mlp_A.shape)}, hs.shape={tuple(hs_A.shape)}")
    result["path_A"] = {
        "mlp_intermediate": mlp_A,
        "hidden_states": hs_A,
        "input_ids": full_ids_A.tolist(),
        "gen_text": gen_text,
        "gen_token_ids": gen_ids,
        "user_text_chars": len(user_text),
        "gen_token_start": -len(gen_ids),   # last len(gen_ids) tokens are generated
    }

    # ─── Save per QA ──────────────────────────────────────
    out_pt = os.path.join(OUT_DIR, f"chain_{name}.pt")
    torch.save(result, out_pt)
    sz = os.path.getsize(out_pt) / 1024**3
    print(f"  [saved] {out_pt}  ({sz:.2f} GB)")
    manifest[name] = {
        "file": out_pt,
        "size_gb": sz,
        "B_seq_len": full_ids_B.shape[0],
        "A_seq_len": full_ids_A.shape[0],
        "A_gen_len": len(gen_ids),
    }
    # free
    del result, mlp_B, hs_B, mlp_A, hs_A
    torch.cuda.empty_cache()
    import gc; gc.collect()


# ─── Save manifest ──────────────────────────────────────
with open(os.path.join(OUT_DIR, "chain_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print(f"\n[Manifest]")
for n, m in manifest.items():
    print(f"  {n}: B_seq={m['B_seq_len']:>4d}  A_seq={m['A_seq_len']:>4d}  size={m['size_gb']:.2f} GB")
print(f"\n[Done]")
