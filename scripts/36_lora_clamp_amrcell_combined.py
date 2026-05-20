"""36_lora_clamp_amrcell_combined.py — 丽萨小姐 三技术组合
  1. LoRA SFT(套话压、intent 提)— 复刻 multi_qa_intent_sft.py 训练
  2. 抑制八股神经元 clamp + 激活功能神经元 boost(chat/neurons.json 精选 ~10 个)
  3. AmrCellMix F 池 105 个(31B QA 差分)注入 L30 α=1.0

流程:
  Phase A: 训 LoRA (4 epoch × 5 QAs ≈ 5min)→ 保存 weights → 释放显存
  Phase B: 重载 E2B + load LoRA + 装 clamp hooks + 装 AmrCellMix hook → 生成丽萨 → 保存
"""
import os, sys, json, struct, time, gc
sys.stdout.reconfigure(encoding="utf-8")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"J:\amr")
DATA_DIR = ROOT / "amr_wtf" / "data"
NEURONS_JSON = ROOT / "amr_wtf" / "chat" / "neurons.json"
MODEL_E2B = str(ROOT / "models" / "gemma-4-E2B-it")
MODEL_31B = str(ROOT / "models" / "gemma-4-31B-it-resharded")
OUT_DIR  = ROOT / "neuron_transplant" / "outputs"
LORA_PATH = OUT_DIR / "lora_intent_for_combined.pt"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16

# LoRA training
N_EPOCHS = 4
LR = 1e-4
LORA_R = 8
LORA_ALPHA = 16
TARGET_MODULES = r".*language_model\.layers\.\d+\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
MAX_PROMPT_TOKENS = 700
W_CONCL = 2.0
W_FILLER = 0.5
W_GLUE = 0.1

# Inference
INJECT_LAYER = 30
ALPHA_CELL = 1.0
GLOBAL_GAIN = 1.0  # 全局 gain factor on clamps
MAX_NEW = 65535
K_TOPK = 30


# ──────────────────────────────────────────────────────
#   Phase A: LoRA training
# ──────────────────────────────────────────────────────
def phase_A_train_lora():
    if LORA_PATH.exists():
        print(f"[Phase A] LoRA exists at {LORA_PATH}, skip training")
        return
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
    from peft import LoraConfig, get_peft_model, TaskType

    print("[Phase A.1] Load E2B for training...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL_E2B, dtype=DTYPE, device_map=DEVICE,
        trust_remote_code=True, attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    print("[Phase A.2] Attach LoRA...", flush=True)
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=TARGET_MODULES,
                     lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.train()
    # gradient checkpointing 大幅省 activation 内存
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("  gradient_checkpointing enabled")
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # Load 5 QAs
    qas = []
    for qid in [1,2,3,4,5]:
        d = json.load(open(DATA_DIR / f"claudeopusQA0{qid}.json", encoding="utf-8"))
        qas.append({
            "qid": qid,
            "input": d["input"],
            "output": d["output"],
            "concl": [s for v in d.get("conclusion_analysis", {}).values() for s in v],
            "glue":  d.get("glue_sentences", []),
        })

    def build_weighted(item):
        prompt = item["input"]; answer = item["output"]
        # 先截 user prompt: 保留首尾,中间用 "..." 替代
        if len(prompt) > 2500:
            prompt = prompt[:800] + "\n\n...（中略）...\n\n" + prompt[-1500:]
        msgs = [{"role":"user","content":prompt},{"role":"assistant","content":answer}]
        full_text = tok.apply_chat_template(msgs, tokenize=False)
        ids = tok(full_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
        # 整体安全上限(保险): assistant 一般 < 1500 tokens
        if ids.shape[0] > MAX_PROMPT_TOKENS + 1500:
            ids = ids[:MAX_PROMPT_TOKENS + 1500]
        # token-level weights
        n = ids.shape[0]
        weights = torch.full((n,), W_FILLER, dtype=torch.float32)
        # Identify assistant content tokens (after "model\n" marker)
        prefix_msgs = [{"role":"user","content":prompt}]
        prefix_text = tok.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=True)
        prefix_ids = tok(prefix_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
        assistant_start = prefix_ids.shape[0]
        print(f"    [{item['qid']}] total={n}, asst_start={assistant_start}, asst_tokens={n - assistant_start}", flush=True)
        # User+prefix part: 0 weight (don't learn input)
        weights[:assistant_start] = 0.0
        # mark conclusion + glue in assistant content
        # decode token-by-token and check substring
        assistant_text_decoded = [tok.decode([tid]) for tid in ids[assistant_start:].tolist()]
        cumlen = 0
        cumstarts = []
        for s in assistant_text_decoded:
            cumstarts.append(cumlen); cumlen += len(s)
        assist_full = "".join(assistant_text_decoded)
        def mark(weight, sublist):
            for sub in sublist:
                sub = sub.strip()
                if not sub: continue
                idx = 0
                while True:
                    p = assist_full.find(sub, idx)
                    if p < 0: break
                    pe = p + len(sub)
                    for i, cs in enumerate(cumstarts):
                        ce = cs + len(assistant_text_decoded[i])
                        if cs < pe and ce > p:
                            weights[assistant_start + i] = weight
                    idx = p + 1
        mark(W_GLUE, item["glue"])
        mark(W_CONCL, item["concl"])
        return ids, weights, assistant_start

    samples = [build_weighted(item) for item in qas]
    print(f"[Phase A.3] Prepared {len(samples)} samples")

    # Optimizer
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

    print(f"[Phase A.4] Train {N_EPOCHS} epochs × {len(samples)} samples...", flush=True)
    step = 0
    for ep in range(N_EPOCHS):
        for ids, weights, asst_start in samples:
            step += 1
            ids = ids.to(DEVICE).unsqueeze(0)
            weights = weights.to(DEVICE)
            labels = ids[0].clone()
            # Forward
            out = model(input_ids=ids, use_cache=False)
            logits = out.logits[0]  # [L, V]
            # Compute per-token CE
            shift_logits = logits[:-1]
            shift_labels = labels[1:]
            shift_weights = weights[1:]
            log_p = F.log_softmax(shift_logits, dim=-1)
            nll = -log_p.gather(1, shift_labels.unsqueeze(1)).squeeze(1)
            # Weighted mean
            wsum = shift_weights.sum().clamp_min(1.0)
            loss = (nll * shift_weights).sum() / wsum
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            print(f"  step {step:>3d} ep{ep+1} loss={loss.item():.4f}", flush=True)

    # Save LoRA state
    lora_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(lora_state, LORA_PATH)
    print(f"[Phase A.5] saved LoRA: {LORA_PATH}, {len(lora_state)} tensors")

    # Cleanup
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────
#   Phase B: Combined inference
# ──────────────────────────────────────────────────────
def phase_B_combined_inference():
    print("\n" + "="*70 + "\n[Phase B] Combined inference\n" + "="*70, flush=True)
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
    from peft import LoraConfig, get_peft_model, TaskType

    # ─── safetensors raw read for 31B ────────────────────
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
        hdr, hlen, p = shard_cache[sn]; mm = hdr[key]
        s = 8 + hlen + mm["data_offsets"][0]
        sz = mm["data_offsets"][1] - mm["data_offsets"][0]
        with open(p, "rb") as f:
            f.seek(s); raw = f.read(sz)
        return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[mm["dtype"]]).reshape(mm["shape"])
    E2B_SAFETENSORS = os.path.join(MODEL_E2B, "model.safetensors")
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

    # ─── F 池 105 + mimic targets ────────────────────────
    print("[B.1] 构造 F 池 105 + mimic targets...", flush=True)
    m_diff = json.load(open(OUT_DIR / "qa_diff_8_full.json", encoding="utf-8"))
    gb01 = json.load(open(OUT_DIR / "qa_diff_31b_GB01.json", encoding="utf-8"))
    # 复用 script 35 的 F 池构造
    seen = set()
    F_pool = []
    for n in m_diff["cross_qa_consistent_B"][:15]:
        key = (n["layer"], n["neuron"])
        if key not in seen: seen.add(key); F_pool.append({"layer":n["layer"],"neuron":n["neuron"]})
    if (55, 1889) not in seen:
        seen.add((55, 1889)); F_pool.append({"layer":55,"neuron":1889})
    for ni in [8484, 16539, 2211, 8220]:
        if (55, ni) not in seen:
            seen.add((55, ni)); F_pool.append({"layer":55,"neuron":ni})
    for src in ["code_functional_top","lit_functional_top","thought_functional_top"]:
        added = 0
        for n in m_diff[src]:
            if added >= 20: break
            key = (n["layer"], n["neuron"])
            if key not in seen: seen.add(key); F_pool.append({"layer":n["layer"],"neuron":n["neuron"]}); added += 1
    for n in gb01["top_B_neurons"]:
        key = (n["layer"], n["neuron"])
        if key not in seen: seen.add(key); F_pool.append({"layer":n["layer"],"neuron":n["neuron"]})
        if len(F_pool) >= 105: break
    F_pool = F_pool[:105]
    print(f"  F pool: {len(F_pool)} neurons")

    embed_e2b = raw_read_e2b("model.language_model.embed_tokens.weight").to(DEVICE).float()
    embed_31b = raw_read_31b("model.language_model.embed_tokens.weight").to(DEVICE).float()
    embed_31b_T = embed_31b.T.contiguous()
    H_e = embed_e2b.shape[1]
    N_pool = len(F_pool)
    gt = torch.zeros(N_pool, H_e); ut = torch.zeros(N_pool, H_e); dt = torch.zeros(N_pool, H_e)
    by_layer = defaultdict(list)
    for i, c in enumerate(F_pool): by_layer[c["layer"]].append((i, c["neuron"]))
    for L in sorted(by_layer.keys()):
        items = by_layer[L]
        idx = torch.tensor([x[1] for x in items], dtype=torch.long, device=DEVICE)
        Wg = raw_read_31b(f"model.language_model.layers.{L}.mlp.gate_proj.weight").to(DEVICE).float()
        Wu = raw_read_31b(f"model.language_model.layers.{L}.mlp.up_proj.weight").to(DEVICE).float()
        Wd = raw_read_31b(f"model.language_model.layers.{L}.mlp.down_proj.weight").to(DEVICE).float()
        gr = Wg.index_select(0, idx); ur = Wu.index_select(0, idx); dc = Wd.index_select(1, idx).T.contiguous()
        _, gi = (gr @ embed_31b_T).topk(K_TOPK, dim=1)
        _, ui = (ur @ embed_31b_T).topk(K_TOPK, dim=1)
        _, di = (dc @ embed_31b_T).topk(K_TOPK, dim=1)
        for k, (fi, _) in enumerate(items):
            gt[fi] = embed_e2b[gi[k]].mean(0).cpu()
            ut[fi] = embed_e2b[ui[k]].mean(0).cpu()
            dt[fi] = embed_e2b[di[k]].mean(0).cpu()
        del Wg, Wu, Wd, gr, ur, dc; torch.cuda.empty_cache()
    del embed_31b, embed_31b_T; torch.cuda.empty_cache()

    # ─── 加载 E2B + LoRA ─────────────────────────────────
    print("\n[B.2] Load E2B + LoRA + clamp neurons...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_E2B, trust_remote_code=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL_E2B, dtype=DTYPE, device_map=DEVICE,
        trust_remote_code=True, attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=TARGET_MODULES,
                     lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, cfg)
    lora_state = torch.load(LORA_PATH, map_location=DEVICE)
    missing, unexpected = model.load_state_dict(lora_state, strict=False)
    print(f"  LoRA loaded: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    for p in model.parameters(): p.requires_grad = False

    text_decoder = model.base_model.model.model.language_model

    # ─── 选用 clamp neurons (lit-oriented anti-八股) ─────
    neurons_db = json.load(open(NEURONS_JSON, encoding="utf-8"))
    selected_neurons = []
    select_ids = {
        # SOP template suppression (all 4)
        "L34#6819","L34#384","L34#1614","L34#6608",
        # Anti-lazy (verified)
        "L16#1298",
        # Lit-specific suppress 八股
        "L27#10024","L32#9383","L31#604","L28#7686","L27#5590","L23#287",
        # Lit-specific boost depth/conclusion
        "L27#6644","L27#8968","L34#8522","L32#8474",
        # General tone neg
        "L26#5430",
        # General long structured pos
        "L27#2890",
    }
    for n in neurons_db["known_neurons"]:
        if n["id"] in select_ids:
            selected_neurons.append({"layer": n["layer"], "index": n["index"],
                                     "gain": n["default_gain"] * GLOBAL_GAIN,
                                     "label": n["label"]})
    print(f"\n  Selected {len(selected_neurons)} clamp neurons:")
    for n in selected_neurons:
        print(f"    L{n['layer']:>2}#{n['index']:<5d}  gain={n['gain']:+.1f}  {n['label']}")

    # Install clamp pre-hooks on each layer's mlp.down_proj
    by_layer_clamp = defaultdict(list)
    for n in selected_neurons:
        by_layer_clamp[n["layer"]].append((n["index"], n["gain"]))
    clamp_hooks = []
    for L, items in by_layer_clamp.items():
        idx_t = torch.tensor([n for n,_ in items], dtype=torch.long, device=DEVICE)
        gain_t = torch.tensor([g for _,g in items], dtype=DTYPE, device=DEVICE)
        def make_pre(idx_local, gain_local):
            def pre(module, inputs):
                x = inputs[0]
                x = x.clone()
                x[..., idx_local] = x[..., idx_local] + gain_local
                return (x,) + inputs[1:]
            return pre
        h = text_decoder.layers[L].mlp.down_proj.register_forward_pre_hook(make_pre(idx_t, gain_t))
        clamp_hooks.append(h)
    print(f"  installed {len(clamp_hooks)} clamp hooks")

    # ─── Build AmrCellMix at L30 ─────────────────────────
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
        h_new = h + ALPHA_CELL * cell(rms_norm(h))
        return (h_new,) + outputs[1:] if isinstance(outputs, tuple) else h_new
    cell_hook = text_decoder.layers[INJECT_LAYER].register_forward_hook(amr_hook)
    print(f"  AmrCellMix attached at L{INJECT_LAYER}, α={ALPHA_CELL}, N={N_pool}")

    # ─── Generate ──────────────────────────────────────
    qa_lisa = json.load(open(DATA_DIR / "claudeopusQA01.json", encoding="utf-8"))
    prompt = qa_lisa["input"]
    chat = tok.apply_chat_template([{"role":"user","content":prompt}],
                                    tokenize=False, add_generation_prompt=True)
    ids_in = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
    L_in = ids_in.input_ids.shape[1]
    print(f"\n[B.3] Generate (input={L_in} tokens, max_new={MAX_NEW})...", flush=True)
    eos_ids = [106, 1]
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**ids_in, max_new_tokens=MAX_NEW, do_sample=False,
                             eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1)
    gen_ids = out[0][L_in:].tolist()
    while gen_ids and gen_ids[-1] in eos_ids:
        gen_ids = gen_ids[:-1]
    text = tok.decode(gen_ids, skip_special_tokens=True)
    dt = time.time() - t0
    print(f"  gen tokens: {len(gen_ids)}, time: {dt:.1f}s")

    out_path = OUT_DIR / "lisa_06_LoRA_clamp_AmrCellMix.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\n[saved] {out_path}")

    for h in clamp_hooks: h.remove()
    cell_hook.remove()


# ──────────────────────────────────────────────────────
if __name__ == "__main__":
    phase_A_train_lora()
    phase_B_combined_inference()
    print("\n[Done]")
