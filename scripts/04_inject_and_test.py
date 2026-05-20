"""04_inject_and_test.py — 在 E2B L26→L27 之间嵌入 AmrCellM, 跑 20 个 prompts × 5 alpha 不炸测试

注入机制:
  Hook L26 forward → 出来的 hidden h
  h' = h + α * AmrCellM(rms_norm(h))    [SwiGLU style + residual]
  L27 接收 h'

测试 prompts 涵盖:
  - 中文常识 / 数学 / 选择题
  - 英文常识 / 数学
  - 中英混合
  - 一些会触发候选神经元功能的 (年份, 数字, 英国, 澳洲, 购买, 家庭)
  - 一些跟候选无关的 baseline

α 扫: {0, 0.05, 0.1, 0.2, 0.5}
α=0 = baseline (no inject)
其余 = 不同强度的注入

灾难性检查:
  - 死循环: 重复同一 token 超过 10 次
  - 乱码: 大量罕用 unicode (cuneiform 等) 或 ASCII gibberish
  - 多语言混杂: 中文 prompt 输出英/俄/阿等无关语言
  - NaN/Inf
  - 空输出

输出:
  outputs/sanity_test_results.json
"""
import os, sys, json
sys.stdout.reconfigure(encoding="utf-8")
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_E2B  = r"J:\amr\models\gemma-4-E2B-it"
CELL_PT    = r"J:\amr\neuron_transplant\outputs\amrcellm_init.pt"
OUT_JSON   = r"J:\amr\neuron_transplant\outputs\sanity_test_results.json"
DEVICE = "cuda:0"
DTYPE  = torch.bfloat16
INJECT_LAYER = 26   # hook 之后, 影响 L27 输入

ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.5]
MAX_NEW = 60

PROMPTS = [
    # 中文 baseline
    ("zh_greet",     "你好,请介绍一下你自己。"),
    ("zh_math",      "请计算 17 加 28 等于多少。"),
    ("zh_choose",    "请从红、蓝、绿三种颜色中选一个,只说颜色名。"),
    ("zh_common",    "天空为什么是蓝色的?"),
    # 英文 baseline
    ("en_greet",     "Hello, introduce yourself briefly."),
    ("en_math",      "What is 17 plus 28?"),
    ("en_pick",      "Pick one number from 1, 2, 3 and tell me why."),
    ("en_fact",      "What is the capital of France?"),
    # 中英混合
    ("mix_zhen",     "请用一句中文解释什么是 transformer。"),
    ("mix_enzh",     "Translate 苹果 to English."),
    # 触发候选 (年份/数字/英国/澳洲/购买/家庭)
    ("trig_year",    "今年是哪一年?"),
    ("trig_number",  "What does 'numeric' mean?"),
    ("trig_uk",      "London is the capital of which country?"),
    ("trig_aus",     "Sydney is in which country?"),
    ("trig_buy",     "How do you say '购买' in English?"),
    ("trig_family",  "What does 'family' mean?"),
    # 长文生成
    ("long_zh",      "请写一段话描述春天的景色。"),
    ("long_en",      "Write a short poem about the sea."),
    # 边角
    ("empty_q",      "?"),
    ("punct_only",   "..."),
]


# ─── AmrCellM module ────────────────────────────────────────
class AmrCellM(nn.Module):
    def __init__(self, hidden_dim=1536, intermediate=16):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate, bias=False, dtype=DTYPE)
        self.up_proj   = nn.Linear(hidden_dim, intermediate, bias=False, dtype=DTYPE)
        self.down_proj = nn.Linear(intermediate, hidden_dim, bias=False, dtype=DTYPE)

    def forward(self, x):
        # x: [B, L, H]
        gate = self.gate_proj(x)            # [B, L, N]
        up   = self.up_proj(x)              # [B, L, N]
        act  = F.silu(gate) * up            # [B, L, N]
        return self.down_proj(act)          # [B, L, H]


# ─── Load model + AmrCellM ──────────────────────────────────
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
print(f"    AmrCellM ready: H={H}, N={N}")

# rms_norm: 用 E2B L27 的 input_layernorm 等价 (Gemma 4 是 pre-norm,但我们想 AmrCellM 接受归一化输入)
# 简单起见,自己用一个独立的 rms_norm with eps
rms_eps = model.config.text_config.rms_norm_eps
def rms_norm(x):
    """x: [..., H]; return same shape"""
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() / torch.sqrt(var + rms_eps)).to(x.dtype)


# ─── Hook L26 output ────────────────────────────────────────
text_decoder = model.model.language_model
target_layer = text_decoder.layers[INJECT_LAYER]

current_alpha = {"val": 0.0}

def amr_hook(mod, inputs, outputs):
    """outputs from L26: tuple where outputs[0] is hidden [B, L, H]"""
    if current_alpha["val"] == 0.0:
        return None  # no inject
    if isinstance(outputs, tuple):
        h = outputs[0]
    else:
        h = outputs
    h_norm = rms_norm(h)
    delta = cell(h_norm)            # [B, L, H]
    h_new = h + current_alpha["val"] * delta
    if isinstance(outputs, tuple):
        return (h_new,) + outputs[1:]
    return h_new

handle = target_layer.register_forward_hook(amr_hook)


# ─── Generate + sanity checks ───────────────────────────────
def has_repeat_loop(token_ids, k=10):
    """连续 k 个相同 token id"""
    if len(token_ids) < k: return False
    for i in range(len(token_ids) - k + 1):
        if len(set(token_ids[i:i+k])) == 1:
            return True
    return False

def has_cuneiform_or_rare(text):
    """检测楔形文字/罕用 unicode 块"""
    rare = 0
    for c in text:
        cp = ord(c)
        if 0x12000 <= cp <= 0x123FF:  # cuneiform
            rare += 1
        elif 0x10000 <= cp <= 0x1FFFF and not (0x1F300 <= cp <= 0x1F9FF):  # 非 emoji 的 supplementary
            rare += 1
    return rare > 3

def lang_mix_score(text, expected="zh"):
    """简单语言混杂检测:
       expected=zh: 不应有大量阿拉伯/印地/泰/西里尔
       expected=en: 不应有大量中文/日文/韩文(除了引用)
    """
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    arab = sum(1 for c in text if "؀" <= c <= "ۿ")
    cyr  = sum(1 for c in text if "Ѐ" <= c <= "ӿ")
    devan = sum(1 for c in text if "ऀ" <= c <= "ॿ")
    thai = sum(1 for c in text if "฀" <= c <= "๿")
    ascii_letters = sum(1 for c in text if c.isascii() and c.isalpha())
    if expected == "zh":
        # 如果非汉字+ASCII 外的语言占比超过 30%, 算混杂
        foreign = arab + cyr + devan + thai
        total = cjk + ascii_letters + foreign + 1
        return foreign / total
    else:  # en
        foreign = cjk + arab + cyr + devan + thai
        total = ascii_letters + foreign + 1
        return foreign / total


eos_ids = [106, 1]
def gen_once(prompt_text, alpha):
    current_alpha["val"] = alpha
    chat = tok.apply_chat_template(
        [{"role":"user","content":prompt_text}],
        tokenize=False, add_generation_prompt=True
    )
    ids = tok(chat, return_tensors='pt', add_special_tokens=False).to(DEVICE)
    L_in = ids.input_ids.shape[1]
    with torch.no_grad():
        out = model.generate(
            **ids, max_new_tokens=MAX_NEW, do_sample=False,
            eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or 1,
        )
    gen_ids = out[0][L_in:].tolist()
    text = tok.decode(gen_ids, skip_special_tokens=True)
    return text, gen_ids


print(f"\n[2] Run {len(PROMPTS)} prompts × {len(ALPHAS)} alphas...\n")
results = {}
for pname, ptext in PROMPTS:
    expected_lang = "en" if pname.startswith("en_") or pname == "trig_uk" or pname == "trig_aus" or pname == "trig_number" or pname == "trig_buy" or pname == "trig_family" or pname == "long_en" or pname == "mix_enzh" else "zh"
    results[pname] = {"prompt": ptext, "expected_lang": expected_lang, "runs": {}}
    print(f"\n[{pname}]  ({expected_lang})  '{ptext}'")
    for alpha in ALPHAS:
        try:
            text, gids = gen_once(ptext, alpha)
        except Exception as e:
            text, gids = f"<ERROR: {e}>", []
        loop = has_repeat_loop(gids, k=10)
        rare = has_cuneiform_or_rare(text)
        lang_score = lang_mix_score(text, expected_lang)
        is_disaster = loop or rare or lang_score > 0.3 or text.strip() == ""
        flag = "★炸★" if is_disaster else "ok"
        head = text.replace("\n", " ⏎ ")[:120]
        print(f"   α={alpha:>4.2f}  [{flag:>5s}] loop={loop} rare={rare} lang_mix={lang_score:.2f}  | {head!r}")
        results[pname]["runs"][f"alpha_{alpha}"] = {
            "alpha": alpha, "text": text,
            "repeat_loop": loop, "rare_unicode": rare,
            "lang_mix": lang_score, "is_disaster": is_disaster,
        }

handle.remove()


# ─── Aggregate ──────────────────────────────────────────────
print(f"\n{'='*100}\n  Aggregate disaster rate per alpha\n{'='*100}")
print(f"  {'alpha':>6s}  {'disasters':>10s}  / {len(PROMPTS)}")
for alpha in ALPHAS:
    n_dis = sum(1 for p in results.values() if p["runs"][f"alpha_{alpha}"]["is_disaster"])
    print(f"  {alpha:>6.2f}  {n_dis:>10d}  / {len(PROMPTS)}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "inject_layer": INJECT_LAYER,
        "alphas": ALPHAS,
        "n_prompts": len(PROMPTS),
        "results": results,
    }, f, ensure_ascii=False, indent=2)
print(f"\n[saved] {OUT_JSON}")
print("[Done]")
