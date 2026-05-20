"""18_analyze_multi_qa.py — 从 10 个 QA 的 [60, 21504] activations 找 cross-task patterns

输入: outputs/multi_qa_acts.pt — {qa_name: {means: [60, 21504], seq_len: int}}

分析:
  1. Cross-validate GB01 的 5 个 if/else 神经元:
     在 10 个 QA 上分别看激活,确认 "code high / literature low"
  2. Code-specific (in code QAs but not in literature):
     score_code = max(code_html_gemini, code_lc_gemini, code_lc_gemma_B)
     score_lit  = max(lit01..lit05)
     diff = code - lit, top 50
  3. Literature-specific:
     diff = lit - code, top 50
  4. gemma_B vs gemma_A 重做 (mean abs full sequence, 而不是 anchor-based)
     看跟之前 anchor-based 结果是否一致

输出:
  outputs/multi_qa_analysis.json
"""
import sys, json, torch
sys.stdout.reconfigure(encoding="utf-8")

DATA = r"J:/amr/neuron_transplant/outputs/multi_qa_acts.pt"
OUT_JSON = r"J:/amr/neuron_transplant/outputs/multi_qa_analysis.json"

print("[1] Load multi_qa_acts...")
data = torch.load(DATA, map_location="cpu", weights_only=False)
print(f"   {len(data)} QAs: {list(data.keys())}")

# Build matrix [N_qa, n_layers, intermediate]
qa_names = list(data.keys())
N = len(qa_names)
example = data[qa_names[0]]["means"]
n_layers, inter = example.shape
print(f"   shape per qa: ({n_layers}, {inter})")

# Group
LIT = ["lit01_lisa","lit02_silence","lit03_walnut","lit04_prison","lit05_intervene"]
CODE = ["code_html_gemini","code_lc_gemini","code_lc_gemma_B"]
GB01_A = "code_lc_gemma_A"
GB01_B = "code_lc_gemma_B"
THOUGHT = "thought_synth_html"


def get_means(name):
    return data[name]["means"]   # [60, 21504]


# ─── 1. Cross-validate GB01 if/else neurons ─────────────
print("\n[2] Cross-validate GB01 if/else neurons across all 10 QAs:")
GB01_CTRL_NEURONS = [
    (13, 18985, "elif/elseif"),
    (15, 3499,  "else/otherwise"),
    (45, 10803, "elif/case"),
    (11, 14177, "else"),
    (58, 5655,  "可以/can multilang"),
    (59, 19487, "relative/absolute"),
]
print(f"  {'neuron':<20s} {'desc':<22s}  " + "  ".join(f"{n[:8]:>8s}" for n in qa_names))
for L, ni, desc in GB01_CTRL_NEURONS:
    vals = [get_means(qa)[L, ni].item() for qa in qa_names]
    row = "  ".join(f"{v:>8.3f}" for v in vals)
    print(f"  L{L:>2}#{ni:<5d}{'':<10s} {desc:<22s}  {row}")


# ─── 2. Code-specific neurons (top diff) ────────────────
print("\n[3] Code-specific neurons (max code - max literature)")
score_lit = torch.stack([get_means(qa) for qa in LIT]).max(dim=0).values   # [60, 21504]
score_code = torch.stack([get_means(qa) for qa in CODE]).max(dim=0).values
diff_code_lit = score_code - score_lit
top = diff_code_lit.flatten().topk(50)
print(f"\n  Top 30 code-specific (code high, lit low):")
print(f"  {'rk':>3s} {'L#neuron':>10s}  {'code':>6s}  {'lit':>6s}  {'diff':>6s}")
top_code = []
for r in range(30):
    idx = top.indices[r].item()
    L, ni = idx // inter, idx % inter
    print(f"  {r+1:>3d} L{L:>2}#{ni:<5d}  {score_code[L,ni]:>6.3f}  {score_lit[L,ni]:>6.3f}  {top.values[r]:>+6.3f}")
    top_code.append({"rank":r+1,"layer":L,"neuron":ni,"diff":top.values[r].item(),
                     "score_code":score_code[L,ni].item(),"score_lit":score_lit[L,ni].item()})


# ─── 3. Literature-specific ──────────────────────────────
print("\n[4] Literature-specific neurons (lit high, code low)")
diff_lit_code = score_lit - score_code
top = diff_lit_code.flatten().topk(50)
print(f"  {'rk':>3s} {'L#neuron':>10s}  {'lit':>6s}  {'code':>6s}  {'diff':>6s}")
top_lit = []
for r in range(30):
    idx = top.indices[r].item()
    L, ni = idx // inter, idx % inter
    print(f"  {r+1:>3d} L{L:>2}#{ni:<5d}  {score_lit[L,ni]:>6.3f}  {score_code[L,ni]:>6.3f}  {top.values[r]:>+6.3f}")
    top_lit.append({"rank":r+1,"layer":L,"neuron":ni,"diff":top.values[r].item(),
                    "score_lit":score_lit[L,ni].item(),"score_code":score_code[L,ni].item()})


# ─── 4. GB01 mean-abs full-seq diff (no anchor) ─────────
print("\n[5] GB01 A vs B (full-sequence mean abs, no anchor)")
diff_B_A = get_means(GB01_B) - get_means(GB01_A)
top = diff_B_A.flatten().topk(50)
print(f"  Top 20 B-unique (full-seq method):")
print(f"  {'rk':>3s} {'L#neuron':>10s}  {'B':>6s}  {'A':>6s}  {'diff':>6s}")
top_b_full = []
for r in range(20):
    idx = top.indices[r].item()
    L, ni = idx // inter, idx % inter
    b, a = get_means(GB01_B)[L,ni].item(), get_means(GB01_A)[L,ni].item()
    print(f"  {r+1:>3d} L{L:>2}#{ni:<5d}  {b:>6.3f}  {a:>6.3f}  {top.values[r]:>+6.3f}")
    top_b_full.append({"rank":r+1,"layer":L,"neuron":ni,"diff":top.values[r].item(),"B":b,"A":a})


# Save
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "qa_names": qa_names,
        "GB01_ctrl_cross_validate": [
            {"layer":L,"neuron":ni,"desc":desc,
             "per_qa": {qa: float(get_means(qa)[L,ni]) for qa in qa_names}}
            for L,ni,desc in GB01_CTRL_NEURONS
        ],
        "code_specific_top50": top_code,
        "literature_specific_top50": top_lit,
        "gb01_full_seq_top50_B_unique": top_b_full,
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")
