"""24_analyze_8qa_full_diff.py — 8 套 QA 完整 path B - path A 差分

输入:
  outputs/multi_qa_acts.pt   (path B = high-quality teacher-force, 10 QAs incl. GB01 A/B)
  outputs/path_A_acts.pt     (path A = 31B self-answer teacher-force, 8 QAs, 这次新跑)

输出:
  outputs/qa_diff_8_full.json
    - per_qa: 每 QA 的 top-K B-active (B>A 功能性) + top-K A-active (A>B 懒惰?)
    - cross_qa_consistent: 8 QA 上 diff 都 > 阈值的神经元(跨任务功能性)
    - group_specific:
       lit_functional: 5 个 lit QA 都 positive, 2 code + 1 thought 不 positive
       code_functional: 2 个 code QA 都 positive, 其他不 positive
       thought_functional: thought QA positive 且其他不 positive
    - candidate_transplant_pool: 推荐移植池 (cross_qa_consistent ∪ group_specific 去重)
"""
import os, sys, json, torch
sys.stdout.reconfigure(encoding="utf-8")

OUTPUTS_DIR = r"J:/amr/neuron_transplant/outputs"
PATH_B_PT = os.path.join(OUTPUTS_DIR, "multi_qa_acts.pt")
PATH_A_PT = os.path.join(OUTPUTS_DIR, "path_A_acts.pt")
OUT_JSON  = os.path.join(OUTPUTS_DIR, "qa_diff_8_full.json")

TOP_K = 100
LAYER_LO = 10       # skip token binding layers
DIFF_THRESHOLD = 0.1  # neuron must have |diff| > 0.1 to count as "fires distinctly"

# 8 QA names (must match path A script naming)
QA_NAMES = [
    "lit01_lisa", "lit02_silence", "lit03_walnut", "lit04_prison", "lit05_intervene",
    "code_html_gemini", "code_lc_gemini",
    "thought_synth_html",
]
GROUP_LIT = QA_NAMES[:5]
GROUP_CODE = QA_NAMES[5:7]
GROUP_THOUGHT = QA_NAMES[7:8]


print("[1] Load path B and path A...")
B = torch.load(PATH_B_PT, map_location="cpu", weights_only=False)
A = torch.load(PATH_A_PT, map_location="cpu", weights_only=False)
print(f"    path B QAs: {list(B.keys())}")
print(f"    path A QAs: {list(A.keys())}")

# verify shape
example = B[QA_NAMES[0]]["means"]
n_layers, inter = example.shape
print(f"    shape: {n_layers} layers x {inter} neurons")


# ─── per-QA diff ──────────────────────────────────────────
print(f"\n[2] Per-QA diff = means_B - means_A, top {TOP_K}")
per_qa = {}
diffs_stack = []   # [n_qa, n_layers, inter]
for qa in QA_NAMES:
    if qa not in B or qa not in A:
        print(f"  [SKIP] {qa}: missing in B or A")
        continue
    diff = B[qa]["means"] - A[qa]["means"]   # [60, 21504]
    # mask early layers
    diff_m = diff.clone()
    diff_m[:LAYER_LO] = 0.0
    diffs_stack.append(diff_m)
    flat = diff_m.flatten()
    pos = flat.topk(TOP_K)
    neg = flat.topk(TOP_K, largest=False)
    top_B = [{"layer": int(idx//inter), "neuron": int(idx%inter),
              "diff": float(flat[idx]),
              "B": float(B[qa]["means"][idx//inter, idx%inter]),
              "A": float(A[qa]["means"][idx//inter, idx%inter])}
             for idx in pos.indices.tolist()]
    top_A = [{"layer": int(idx//inter), "neuron": int(idx%inter),
              "diff": float(flat[idx]),
              "B": float(B[qa]["means"][idx//inter, idx%inter]),
              "A": float(A[qa]["means"][idx//inter, idx%inter])}
             for idx in neg.indices.tolist()]
    per_qa[qa] = {
        "diff_stats": {
            "mean": float(diff.mean()), "max": float(diff.max()), "min": float(diff.min()),
            "n_positive_above_thresh": int((diff_m > DIFF_THRESHOLD).sum()),
            "n_negative_below_thresh": int((diff_m < -DIFF_THRESHOLD).sum()),
        },
        "top_B_active": top_B[:30],   # save 30 for JSON brevity
        "top_A_active": top_A[:30],
    }
    print(f"  {qa:25s}  +mean={diff.mean():+.4f}  max={diff.max():+.4f}  "
          f"min={diff.min():+.4f}  #B+={int((diff_m>DIFF_THRESHOLD).sum()):>5d}  "
          f"#A+={int((diff_m<-DIFF_THRESHOLD).sum()):>5d}")


# ─── Cross-QA consistency ────────────────────────────────
print(f"\n[3] Cross-QA consistency:")
if len(diffs_stack) == len(QA_NAMES):
    diffs_t = torch.stack(diffs_stack)   # [n_qa, 60, 21504]
    n_qa = diffs_t.shape[0]
    # B-active across all 8: diff > THRESH in every QA
    all_positive_mask = (diffs_t > DIFF_THRESHOLD).all(dim=0)
    consistent_B_count = int(all_positive_mask.sum())
    print(f"    Neurons with diff > {DIFF_THRESHOLD} in ALL {n_qa} QAs: {consistent_B_count}")
    # rank these by min positive diff (most robust signal)
    min_diff = diffs_t.min(dim=0).values   # [60, 21504]
    min_diff_masked = min_diff.clone()
    min_diff_masked[~all_positive_mask] = -999.0
    top_cross = min_diff_masked.flatten().topk(TOP_K)
    cross_B_list = []
    for r in range(TOP_K):
        idx = top_cross.indices[r].item()
        if top_cross.values[r] <= -999.0: break
        L, ni = idx//inter, idx%inter
        per_qa_diffs = {qa: float(diffs_stack[i][L, ni]) for i, qa in enumerate(QA_NAMES)}
        cross_B_list.append({
            "layer": int(L), "neuron": int(ni),
            "min_diff": float(top_cross.values[r]),
            "max_diff": float(diffs_t[:, L, ni].max()),
            "per_qa_diff": per_qa_diffs,
        })
    print(f"    top 10 cross-QA consistent B-active:")
    for r, e in enumerate(cross_B_list[:10]):
        print(f"      {r+1:>2d}. L{e['layer']:>2}#{e['neuron']:<5d}  "
              f"min={e['min_diff']:>5.2f}  max={e['max_diff']:>5.2f}")
else:
    print("    [SKIP] Not all 8 QAs have data")
    cross_B_list = []


# ─── Group-specific ──────────────────────────────────────
print(f"\n[4] Group-specific neurons:")
def group_diff_max(qa_list):
    return torch.stack([diffs_stack[QA_NAMES.index(q)] for q in qa_list]).min(dim=0).values

def group_diff_min(qa_list):
    return torch.stack([diffs_stack[QA_NAMES.index(q)] for q in qa_list]).max(dim=0).values

def group_specific_top(in_group, out_group, K=50):
    """in_group all positive (min > thresh), out_group all close to zero (max < smaller thresh)"""
    in_min = group_diff_max(in_group)  # this is min, naming oops
    in_min[:LAYER_LO] = -999.0
    out_max = group_diff_min(out_group)  # max
    # condition: in_min > THRESHOLD AND out_max < THRESHOLD
    mask = (in_min > DIFF_THRESHOLD) & (out_max < DIFF_THRESHOLD)
    if mask.sum() == 0:
        return []
    scored = in_min - out_max
    scored[~mask] = -999.0
    top = scored.flatten().topk(min(K, int(mask.sum())))
    out = []
    for r in range(top.values.shape[0]):
        if top.values[r] <= -999.0: break
        idx = top.indices[r].item()
        L, ni = idx//inter, idx%inter
        per_qa_diffs = {qa: float(diffs_stack[i][L, ni]) for i, qa in enumerate(QA_NAMES)}
        out.append({
            "layer": int(L), "neuron": int(ni),
            "in_min_diff": float(in_min[L, ni]),
            "out_max_diff": float(out_max[L, ni]),
            "score": float(top.values[r]),
            "per_qa_diff": per_qa_diffs,
        })
    return out


if len(diffs_stack) == len(QA_NAMES):
    lit_func = group_specific_top(GROUP_LIT, GROUP_CODE + GROUP_THOUGHT, K=50)
    code_func = group_specific_top(GROUP_CODE, GROUP_LIT + GROUP_THOUGHT, K=50)
    thought_func = group_specific_top(GROUP_THOUGHT, GROUP_LIT + GROUP_CODE, K=50)
    print(f"    lit_functional   (5 lit + ↑, 3 other + ≤thresh): {len(lit_func)}")
    print(f"    code_functional  (2 code + ↑, 6 other + ≤thresh): {len(code_func)}")
    print(f"    thought_functional (1 thought + ↑, 7 other + ≤thresh): {len(thought_func)}")
    print(f"    top 5 code-specific:")
    for e in code_func[:5]:
        print(f"      L{e['layer']:>2}#{e['neuron']:<5d}  in_min={e['in_min_diff']:>5.2f}  out_max={e['out_max_diff']:>5.2f}")
else:
    lit_func, code_func, thought_func = [], [], []


# ─── Candidate transplant pool (union, deduplicate) ─────
print(f"\n[5] Combine candidate transplant pool:")
seen = set()
pool = []
def add_neurons(group_name, group_list):
    for e in group_list:
        key = (e["layer"], e["neuron"])
        if key not in seen:
            seen.add(key)
            pool.append({**e, "source_group": group_name})
add_neurons("cross_all_8", cross_B_list[:50])
add_neurons("lit_functional", lit_func[:30])
add_neurons("code_functional", code_func[:30])
add_neurons("thought_functional", thought_func[:30])
print(f"    unique transplant candidates: {len(pool)}")
# layer distribution
layer_hist = {}
for e in pool:
    layer_hist[e["layer"]] = layer_hist.get(e["layer"], 0) + 1
print(f"    layer distribution: {dict(sorted(layer_hist.items()))}")


# ─── Save ────────────────────────────────────────────────
out = {
    "meta": {
        "path_B_source": "multi_qa_acts.pt (high-quality teacher-force, server_17)",
        "path_A_source": "path_A_acts.pt (31B self-answer teacher-force, server_23)",
        "n_layers": n_layers, "intermediate": inter,
        "layer_lo": LAYER_LO, "diff_threshold": DIFF_THRESHOLD, "top_k": TOP_K,
        "qa_names": QA_NAMES, "groups": {"lit": GROUP_LIT, "code": GROUP_CODE, "thought": GROUP_THOUGHT},
    },
    "per_qa": per_qa,
    "cross_qa_consistent_B": cross_B_list,
    "lit_functional_top": lit_func,
    "code_functional_top": code_func,
    "thought_functional_top": thought_func,
    "transplant_candidate_pool": pool,
    "transplant_layer_hist": layer_hist,
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")
print("[Done]")
