"""03_build_amrcellm.py — 用 mimic targets 直接初始化 AmrCellM 权重

AmrCellM 结构 (SwiGLU, 跟 E2B MLP 同样的 shape 标准):
    gate_proj: Linear(1536, 16)  → W_gate ∈ R^(16, 1536)
    up_proj:   Linear(1536, 16)  → W_up   ∈ R^(16, 1536)
    down_proj: Linear(16, 1536)  → W_down ∈ R^(1536, 16)
  forward(x) = down_proj( SiLU(gate_proj(x)) * up_proj(x) )

初始化:
  W_gate[j, :] = norm_direction(gate_target_j) * scale_gate
  W_up[j, :]   = norm_direction(up_target_j)   * scale_up
  W_down[:, j] = norm_direction(down_target_j) * scale_down

其中 scale_* = E2B 自身 MLP 内部 row/col 的中位 norm,确保 AmrCellM 的量级跟 E2B 自带 MLP 一致

输出:
  outputs/amrcellm_init.pt   (state_dict + meta)
"""
import os, sys, json
sys.stdout.reconfigure(encoding="utf-8")
import torch

MIMIC_PT = r"J:\amr\neuron_transplant\outputs\mimic_targets.pt"
MODEL_E2B = r"J:\amr\models\gemma-4-E2B-it"
OUT_PT = r"J:\amr\neuron_transplant\outputs\amrcellm_init.pt"
DEVICE = "cuda:0"


# ─── Load targets ──────────────────────────────────────────────
print("[1] Load mimic_targets...", flush=True)
data = torch.load(MIMIC_PT, map_location="cpu", weights_only=False)
gate_t = data["gate_targets"]    # [16, 1536]
up_t   = data["up_targets"]
down_t = data["down_targets"]
N, H = gate_t.shape
print(f"    N={N}, H={H}")


# ─── Probe E2B MLP weight norm distribution ────────────────────
print("\n[2] Probe E2B MLP weight norm scale (for size matching)...", flush=True)
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    MODEL_E2B, dtype=torch.bfloat16, device_map=DEVICE,
    trust_remote_code=True,
)
text_decoder = model.model.language_model
# 我们插入位置: L26→L27 之间, 所以参考 L26 和 L27 的 MLP weight scale
L_ref = 26
gate_w_ref = text_decoder.layers[L_ref].mlp.gate_proj.weight.detach().float().cpu()  # [12288, 1536]
up_w_ref   = text_decoder.layers[L_ref].mlp.up_proj.weight.detach().float().cpu()
down_w_ref = text_decoder.layers[L_ref].mlp.down_proj.weight.detach().float().cpu()    # [1536, 12288]
gate_norms = gate_w_ref.norm(dim=1)  # 每行的 L2 norm, [12288]
up_norms   = up_w_ref.norm(dim=1)
down_norms = down_w_ref.norm(dim=0)  # 每列的 L2 norm, [12288]
scale_gate = gate_norms.median().item()
scale_up   = up_norms.median().item()
scale_down = down_norms.median().item()
print(f"    L{L_ref} gate row median norm: {scale_gate:.3f}  (min={gate_norms.min():.3f}, max={gate_norms.max():.3f})")
print(f"    L{L_ref} up   row median norm: {scale_up:.3f}")
print(f"    L{L_ref} down col median norm: {scale_down:.3f}")

# 释放模型
del model
torch.cuda.empty_cache()


# ─── Build AmrCellM init ────────────────────────────────────
print(f"\n[3] Build AmrCellM init (N={N})...", flush=True)
def normalize_to_scale(tgt, scale):
    """tgt: [N, H]; scale: float; return [N, H] with each row's norm = scale"""
    norms = tgt.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return tgt / norms * scale

W_gate = normalize_to_scale(gate_t, scale_gate)   # [N, H]
W_up   = normalize_to_scale(up_t,   scale_up)     # [N, H]
W_down_T = normalize_to_scale(down_t, scale_down) # [N, H]  → 转置后变 [H, N]
W_down = W_down_T.T.contiguous()                  # [H, N]

print(f"    W_gate shape={tuple(W_gate.shape)}, ||row[0]||={W_gate[0].norm():.3f} (target {scale_gate:.3f})")
print(f"    W_up   shape={tuple(W_up.shape)}, ||row[0]||={W_up[0].norm():.3f}")
print(f"    W_down shape={tuple(W_down.shape)}, ||col[0]||={W_down[:,0].norm():.3f}")


# ─── State dict ────────────────────────────────────────────
state_dict = {
    "gate_proj.weight": W_gate.to(torch.bfloat16),
    "up_proj.weight":   W_up.to(torch.bfloat16),
    "down_proj.weight": W_down.to(torch.bfloat16),
}

torch.save({
    "state_dict": state_dict,
    "N": N, "H": H,
    "scale_gate": scale_gate,
    "scale_up": scale_up,
    "scale_down": scale_down,
    "candidates": data["candidates"],
}, OUT_PT)
print(f"\n[saved] {OUT_PT}")
print(f"\nAmrCellM module spec: in=H={H}, intermediate=N={N}, out=H={H}")
print("[Done]")
