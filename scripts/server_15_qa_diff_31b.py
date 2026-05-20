"""server_15_qa_diff_31b.py — 真实激活 QA 差分(在 A800-80GB 上跑 31B BF16)

复刻 amr_wtf/probe_GB01_blockwise.py 的逻辑, 但模型换 31B:
  1. 读 gemma_code_GB01.json (A 错答案 vs B 对答案)
  2. 用 31B BF16 load 一次 (~58 GB on 80GB GPU, 余 ~20 GB 给 KV cache + hook 数据)
  3. 对 A 和 B 各跑一次 prefill:
       hook 每层 MLP 的 SiLU(gate)*up 中间激活 (intermediate=21504 dim)
       per-anchor 窗口内的 mean activation
  4. 计算 cross-side ranking:
       score_in_A[layer, neuron] = max over A anchors of |mean activation|
       score_in_B[layer, neuron] = max over B anchors of |mean activation|
       diff_score = score_in_B - score_in_A
  5. Top N by |diff_score| → B-correct-active 神经元

只在 layer >= 10 收集 (早期表层 binding 神经元跳过)

输出:
  /root/autodl-tmp/qa_diff_31b_GB01.pt    (raw mean activations per anchor)
  /root/autodl-tmp/qa_diff_31b_GB01.json  (top 50 B-unique + top 50 A-unique 神经元 + spec)
"""
from __future__ import annotations
import os, sys, json, time, difflib, gc
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/root/autodl-tmp/gemma-4-31B-it"
QA_PATH    = "/root/autodl-tmp/qa_data/gemma_code_GB01.json"   # 上传后
OUT_PT     = "/root/autodl-tmp/qa_diff_31b_GB01.pt"
OUT_JSON   = "/root/autodl-tmp/qa_diff_31b_GB01.json"

DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
L_LO   = 10       # 跳过 L0-L9 表层 binding
TOP_N  = 50       # 各取 top-50
FUZZY_MIN = 0.5   # anchor 模糊匹配阈值


# ─── Load QA pair ─────────────────────────────────────
print("[1] Load QA pair...", flush=True)
qa = json.load(open(QA_PATH, "r", encoding="utf-8"))
A_item = qa["A"][0]; B_item = qa["B"][0]
keypoints = qa["keypoints"]
print(f"    A query: {len(A_item['query'])} chars,  A cot: {len(A_item['cot'])}, A resp: {len(A_item['response'])}")
print(f"    B query: {len(B_item['query'])} chars,  B cot: {len(B_item['cot'])}, B resp: {len(B_item['response'])}")
print(f"    {len(keypoints)} B-keypoints from anchors")


# ─── Load 31B ─────────────────────────────────────────
print(f"\n[2] Load 31B BF16 to A800...", flush=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=DTYPE, device_map=DEVICE,
    trust_remote_code=True, attn_implementation="eager",
    low_cpu_mem_usage=True,
)
model.eval()
for p in model.parameters(): p.requires_grad = False
print(f"    loaded in {time.time()-t0:.1f}s")
print(f"    GPU usage: {torch.cuda.memory_allocated()/1024**3:.1f} GiB / {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GiB")

text_decoder = model.model.language_model if hasattr(model.model, 'language_model') else model.model
n_layers = len(text_decoder.layers)
intermediate = text_decoder.layers[L_LO].mlp.gate_proj.out_features
hidden = text_decoder.layers[L_LO].mlp.gate_proj.in_features
print(f"    n_layers={n_layers}, hidden={hidden}, intermediate={intermediate}")


# ─── Build chat sequence (A and B independent) ────────
def build_seq(item):
    """构造完整 chat sequence: [user prompt] + [assistant: cot + response]"""
    msgs = [
        {"role": "user", "content": item["query"]},
        {"role": "assistant", "content": item["cot"] + "\n\n" + item["response"]},
    ]
    # transformers 5.x 推荐 raw text 路径
    text = tok.apply_chat_template(msgs, tokenize=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return ids


# ─── Locate anchor token windows ─────────────────────
def find_anchor_window(full_ids, anchor_text):
    decoded = tok.decode(full_ids.tolist(), skip_special_tokens=False)
    char_start = decoded.find(anchor_text)
    if char_start < 0:
        # fuzzy
        sm = difflib.SequenceMatcher(None, decoded, anchor_text, autojunk=False)
        blocks = [b for b in sm.get_matching_blocks() if b.size >= 10]
        if not blocks: return None
        matched = sum(b.size for b in blocks)
        if matched < FUZZY_MIN * len(anchor_text): return None
        char_start = min(b.a for b in blocks)
    char_end = char_start + len(anchor_text)
    # convert char offsets to token offsets via incremental decode
    # 简化:遍历 token ids, 累积 decoded length 找出 token 范围
    L = len(full_ids)
    cumulative = [0]
    cur = ""
    for i in range(L):
        cur = tok.decode(full_ids[:i+1].tolist(), skip_special_tokens=False)
        cumulative.append(len(cur))
    # find tok_start, tok_end
    tok_start = next((i for i, c in enumerate(cumulative) if c > char_start), None)
    tok_end = next((i for i, c in enumerate(cumulative) if c >= char_end), L)
    if tok_start is None: return None
    return (max(0, tok_start - 1), min(L, tok_end + 1))


# ─── Hook MLP activation ─────────────────────────────
# 在每层的 mlp.down_proj forward_pre_hook 抓 input (= SiLU(gate)*up activation)
def run_with_hooks(input_ids):
    L = input_ids.shape[0]
    # collect: per-layer activation tensor [L, intermediate] streaming
    activations = {}   # layer_idx -> tensor on GPU [L, intermediate]
    handles = []
    for li in range(L_LO, n_layers):
        def make_hook(li=li):
            def pre(mod, inputs):
                activations[li] = inputs[0][0].detach().to(torch.float32).cpu()  # [L, intermediate]
            return pre
        h = text_decoder.layers[li].mlp.down_proj.register_forward_pre_hook(make_hook())
        handles.append(h)
    with torch.no_grad():
        _ = model(input_ids=input_ids.unsqueeze(0).to(DEVICE), use_cache=False)
    for h in handles: h.remove()
    return activations


# ─── Process A and B ─────────────────────────────────
print(f"\n[3] Build sequences + run prefills...", flush=True)
A_ids = build_seq(A_item)
B_ids = build_seq(B_item)
print(f"    A sequence: {len(A_ids)} tokens")
print(f"    B sequence: {len(B_ids)} tokens")

print(f"\n[4] Forward A (record MLP activations)...", flush=True)
t0 = time.time()
act_A = run_with_hooks(A_ids)
print(f"    A prefill done in {time.time()-t0:.1f}s, layers captured: {len(act_A)}")
print(f"    GPU usage: {torch.cuda.memory_allocated()/1024**3:.1f} GiB")

print(f"\n[5] Forward B...", flush=True)
t0 = time.time()
act_B = run_with_hooks(B_ids)
print(f"    B prefill done in {time.time()-t0:.1f}s")

# Note: act_A[li] is [len_A, intermediate], act_B[li] is [len_B, intermediate]


# ─── Find anchor windows ─────────────────────────────
# B-side anchors from keypoints
B_windows = []
for kp in keypoints:
    win = find_anchor_window(B_ids, kp["anchor"])
    if win:
        B_windows.append({"name": kp["name"], "anchor": kp["anchor"], "start": win[0], "end": win[1]})
        print(f"  B anchor '{kp['name']}': tok [{win[0]},{win[1]})")
    else:
        print(f"  B anchor '{kp['name']}': NOT FOUND")

# A-side anchors: use distinctive parts of A.cot/response that aren't in B
# 简化: 取 A 整段 cot 末尾 30%, response 整段, 各算一个窗口
A_windows = [
    {"name": "A_cot_tail", "anchor": "tail of A cot", "start": int(len(A_ids)*0.4), "end": int(len(A_ids)*0.7)},
    {"name": "A_resp", "anchor": "A response", "start": int(len(A_ids)*0.7), "end": len(A_ids)},
]


# ─── Score in A / B per layer per neuron ─────────────
print(f"\n[6] Score per anchor...", flush=True)
score_in_A = torch.zeros(n_layers, intermediate)
score_in_B = torch.zeros(n_layers, intermediate)

for li in range(L_LO, n_layers):
    if li not in act_A or li not in act_B: continue
    aA = act_A[li]   # [len_A, intermediate]
    aB = act_B[li]
    # max over A_windows
    sA = torch.zeros(intermediate)
    for w in A_windows:
        win_act = aA[w["start"]:w["end"]].abs().mean(0)
        sA = torch.maximum(sA, win_act)
    score_in_A[li] = sA
    # max over B_windows
    sB = torch.zeros(intermediate)
    for w in B_windows:
        win_act = aB[w["start"]:w["end"]].abs().mean(0)
        sB = torch.maximum(sB, win_act)
    score_in_B[li] = sB

diff_score = score_in_B - score_in_A   # > 0 = B-unique-active


# ─── Find top neurons ────────────────────────────────
flat = diff_score.flatten()
# Top B-unique
top_B_indices = flat.topk(TOP_N).indices.tolist()
top_B_neurons = [(idx // intermediate, idx % intermediate, flat[idx].item()) for idx in top_B_indices]
# Top A-unique (most negative diff)
top_A_indices = flat.topk(TOP_N, largest=False).indices.tolist()
top_A_neurons = [(idx // intermediate, idx % intermediate, flat[idx].item()) for idx in top_A_indices]

print(f"\nTop {TOP_N} B-unique active neurons (high in B, low in A):")
for r, (li, ni, score) in enumerate(top_B_neurons[:20]):
    print(f"  {r+1:>3d}. L{li}#{ni:<5d}  diff={score:+.3f}  (B={score_in_B[li,ni]:.3f}, A={score_in_A[li,ni]:.3f})")

print(f"\nTop {TOP_N} A-unique active neurons (high in A, low in B, '错答案特征'):")
for r, (li, ni, score) in enumerate(top_A_neurons[:20]):
    print(f"  {r+1:>3d}. L{li}#{ni:<5d}  diff={score:+.3f}  (B={score_in_B[li,ni]:.3f}, A={score_in_A[li,ni]:.3f})")


# ─── Save ────────────────────────────────────────────
print(f"\n[7] Saving...", flush=True)
torch.save({
    "score_in_A": score_in_A, "score_in_B": score_in_B, "diff_score": diff_score,
    "top_B_neurons": top_B_neurons, "top_A_neurons": top_A_neurons,
    "A_windows": A_windows, "B_windows": B_windows,
    "A_seq_len": len(A_ids), "B_seq_len": len(B_ids),
}, OUT_PT)
print(f"    saved {OUT_PT}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "model": "google/gemma-4-31B-it",
        "QA": "gemma_code_GB01",
        "top_B_neurons": [{"layer": int(li), "neuron": int(ni), "diff": float(s),
                           "score_B": float(score_in_B[li,ni]),
                           "score_A": float(score_in_A[li,ni])}
                          for li, ni, s in top_B_neurons],
        "top_A_neurons": [{"layer": int(li), "neuron": int(ni), "diff": float(s),
                           "score_B": float(score_in_B[li,ni]),
                           "score_A": float(score_in_A[li,ni])}
                          for li, ni, s in top_A_neurons],
        "A_windows": A_windows, "B_windows": B_windows,
        "A_seq_len": len(A_ids), "B_seq_len": len(B_ids),
        "n_layers_scored": n_layers - L_LO,
    }, f, ensure_ascii=False, indent=2)
print(f"    saved {OUT_JSON}")
print("\n[Done]")
