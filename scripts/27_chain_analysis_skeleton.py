"""27_chain_analysis_skeleton.py — chain pt 数据本地分析骨架

需要的输入(每个 chain_*.pt):
  path_A/B.mlp_intermediate: bf16 [60, seq, 21504]
  path_A/B.hidden_states:    bf16 [61, seq, 5376]
  path_A.gen_text, gen_token_ids, gen_token_start
  input_ids, user_text_chars

提供分析(子命令):
  1. summary              - 各 chain 的形状/激活分布快报
  2. divergence <name>    - A vs B 逐 token 激活余弦分歧曲线
  3. neuron_trace <name> <L> <ni>  - 单神经元 path A/B 逐 token 激活时序
  4. layer_logit_lens <name> <pos> - 在 token 位置 pos,所有 60 层 logit lens top-5
  5. cross_qa_top         - 跨 3 个 QA 全程激活最强的神经元 top
"""
import os, sys, json, argparse
sys.stdout.reconfigure(encoding="utf-8")
import torch

OUT_DIR = r"J:\amr\neuron_transplant\outputs"
MODEL_31B = r"J:\amr\models\gemma-4-31B-it-resharded"

CHAIN_FILES = {
    "code_html_gemini":   os.path.join(OUT_DIR, "chain_code_html_gemini.pt"),
    "code_lc_gemini":     os.path.join(OUT_DIR, "chain_code_lc_gemini.pt"),
    "thought_synth_html": os.path.join(OUT_DIR, "chain_thought_synth_html.pt"),
}


def load_chain(name):
    f = CHAIN_FILES[name]
    if not os.path.exists(f):
        raise FileNotFoundError(f"{f} 不存在 — 下载未完成?")
    print(f"[load] {name}  ({os.path.getsize(f)/1024**3:.2f} GB)", flush=True)
    return torch.load(f, map_location="cpu", weights_only=False)


def cmd_summary():
    print("\n=== Summary ===")
    for name in CHAIN_FILES:
        if not os.path.exists(CHAIN_FILES[name]):
            print(f"  {name}: MISSING")
            continue
        d = load_chain(name)
        for path in ["path_A", "path_B"]:
            mlp = d[path]["mlp_intermediate"]
            hs  = d[path]["hidden_states"]
            L_seq = mlp.shape[1]
            # 激活强度: per layer mean
            per_layer_mean = mlp.float().abs().mean(dim=(1,2))   # [60]
            print(f"  {name}/{path}: seq={L_seq:>4d}  hs.shape={tuple(hs.shape)}")
            print(f"    per-layer mean abs (L0/15/30/45/59): "
                  f"{per_layer_mean[0]:.3f}/{per_layer_mean[15]:.3f}/"
                  f"{per_layer_mean[30]:.3f}/{per_layer_mean[45]:.3f}/{per_layer_mean[59]:.3f}")
        del d


def cmd_divergence(name):
    """A 和 B 在每个 token 位置的激活模式分歧度(用 MLP intermediate 的 cosine)。
    需要先对齐 — A 和 B 序列长度不同,只比较 token 位置 [0, min(L_A, L_B))。"""
    d = load_chain(name)
    A_mlp = d["path_A"]["mlp_intermediate"]   # [60, L_A, 21504]
    B_mlp = d["path_B"]["mlp_intermediate"]   # [60, L_B, 21504]
    L = min(A_mlp.shape[1], B_mlp.shape[1])
    A_mlp = A_mlp[:, :L].float()
    B_mlp = B_mlp[:, :L].float()
    # for each layer, for each pos: cosine
    A_norm = A_mlp.norm(dim=2, keepdim=True).clamp_min(1e-6)
    B_norm = B_mlp.norm(dim=2, keepdim=True).clamp_min(1e-6)
    cos = (A_mlp * B_mlp).sum(dim=2) / A_norm.squeeze(-1) / B_norm.squeeze(-1)  # [60, L]
    # save + summary
    out_pt = os.path.join(OUT_DIR, f"divergence_{name}.pt")
    torch.save({"cosine_per_layer_pos": cos, "L": L, "name": name}, out_pt)
    print(f"\n=== Divergence {name} (path A vs B mlp cosine, [60, {L}]) ===")
    print(f"  saved: {out_pt}")
    # find max divergence positions per layer
    div = 1 - cos   # 距离
    print(f"\n  Per-layer max divergence position (top 3 positions per L):")
    for L_show in [10, 20, 30, 40, 50, 55, 59]:
        if L_show >= cos.shape[0]: continue
        top = div[L_show].topk(3)
        positions = top.indices.tolist()
        dists = top.values.tolist()
        print(f"    L{L_show:>2}: top divergence at pos {positions}  dist={[f'{d:.2f}' for d in dists]}")


def cmd_neuron_trace(name, layer, neuron):
    """逐 token 看 (L, ni) 神经元在 path A vs B 的激活轨迹"""
    d = load_chain(name)
    A_v = d["path_A"]["mlp_intermediate"][layer, :, neuron].float()
    B_v = d["path_B"]["mlp_intermediate"][layer, :, neuron].float()
    print(f"\n=== Neuron L{layer}#{neuron} in {name} ===")
    print(f"  path A: seq={len(A_v)}, mean abs={A_v.abs().mean():.4f}, "
          f"max={A_v.abs().max():.4f} @ pos={A_v.abs().argmax()}")
    print(f"  path B: seq={len(B_v)}, mean abs={B_v.abs().mean():.4f}, "
          f"max={B_v.abs().max():.4f} @ pos={B_v.abs().argmax()}")
    # save trace
    out_pt = os.path.join(OUT_DIR, f"neuron_L{layer}_n{neuron}_{name}.pt")
    torch.save({"A": A_v, "B": B_v, "layer": layer, "neuron": neuron, "name": name}, out_pt)
    print(f"  saved: {out_pt}")


def cmd_layer_logit_lens(name, pos):
    """在 token 位置 pos,所有层 hidden_states 做 logit lens, top-5 vocab。
    需要 31B embed.T 做投影 (5376 x 262144) 但只读一次。"""
    # raw read 31B embed once
    import struct
    DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    idx_path = os.path.join(MODEL_31B, "model.safetensors.index.json")
    weight_map = json.load(open(idx_path))["weight_map"]
    embed_key = "model.language_model.embed_tokens.weight"
    shard_name = weight_map[embed_key]
    shard_path = os.path.join(MODEL_31B, shard_name)
    with open(shard_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8")); hdr.pop("__metadata__", None)
    m = hdr[embed_key]
    s = 8 + hlen + m["data_offsets"][0]
    sz = m["data_offsets"][1] - m["data_offsets"][0]
    with open(shard_path, "rb") as f:
        f.seek(s); raw = f.read(sz)
    embed = torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[m["dtype"]]).reshape(m["shape"]).float()
    print(f"  embed shape: {tuple(embed.shape)}", flush=True)

    # tokenizer for decoding
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_31B, trust_remote_code=True)

    d = load_chain(name)
    for path in ["path_A", "path_B"]:
        hs = d[path]["hidden_states"].float()   # [61, seq, 5376]
        if pos >= hs.shape[1]:
            print(f"  {path}: pos {pos} >= seq {hs.shape[1]}, skip"); continue
        print(f"\n=== Logit lens {name}/{path} at pos {pos} ===")
        for L in range(0, hs.shape[0], 5):
            h_at = hs[L, pos]   # [5376]
            logits = h_at @ embed.T   # [262144]
            top = logits.topk(5)
            toks = [tok.decode([i.item()]) for i in top.indices]
            print(f"  L{L:>2}: " + "  ".join(f"{t!r}({v:.1f})" for t,v in zip(toks, top.values)))


def cmd_cross_qa_top():
    """跨 3 个 QA 找 path_B 最稳定激活的 top 神经元 (consistent + strong)"""
    print("\n=== Cross-QA strong neurons (path_B) ===")
    avg_acts = None
    for name in CHAIN_FILES:
        if not os.path.exists(CHAIN_FILES[name]):
            print(f"  {name}: MISSING, skip")
            continue
        d = load_chain(name)
        mlp_B = d["path_B"]["mlp_intermediate"].float()   # [60, L, 21504]
        # 平均 abs 激活 over tokens
        m = mlp_B.abs().mean(dim=1)   # [60, 21504]
        if avg_acts is None:
            avg_acts = m
        else:
            avg_acts = torch.min(avg_acts, m)   # min across QAs = 稳健最低值
        del d, mlp_B
    if avg_acts is None:
        print("  no chains found"); return
    flat = avg_acts.flatten()
    top = flat.topk(30)
    print(f"  Top 30 neurons by min mean-abs across 3 QAs (path_B):")
    for r in range(30):
        idx = top.indices[r].item()
        L, ni = idx // avg_acts.shape[1], idx % avg_acts.shape[1]
        print(f"    {r+1:>3d}. L{L:>2}#{ni:<5d}  min_mean_abs={top.values[r]:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["summary","divergence","neuron_trace","layer_logit_lens","cross_qa_top"])
    ap.add_argument("--name", default="code_lc_gemini")
    ap.add_argument("--layer", type=int, default=58)
    ap.add_argument("--neuron", type=int, default=7996)
    ap.add_argument("--pos", type=int, default=-1)
    args = ap.parse_args()

    if args.cmd == "summary":
        cmd_summary()
    elif args.cmd == "divergence":
        cmd_divergence(args.name)
    elif args.cmd == "neuron_trace":
        cmd_neuron_trace(args.name, args.layer, args.neuron)
    elif args.cmd == "layer_logit_lens":
        cmd_layer_logit_lens(args.name, args.pos)
    elif args.cmd == "cross_qa_top":
        cmd_cross_qa_top()
