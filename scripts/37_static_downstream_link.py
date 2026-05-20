"""37_static_downstream_link.py — 105 个源神经元的下游静态权重链路分析

目的: 找出 105 个 functional 源神经元的 down_proj 列(残差写入方向)
     在 L_a+1..L59 的下游层中, 哪些 gate_proj 行(残差读取方向) 与之对齐.
     高 cosine 的下游 neuron = 对源残差写入"感兴趣"的接收者.

数学:
  对源 (L_a, n_a):
    down_col = Wd_{L_a}[:, n_a]  shape=[H]  (它写进残差的方向)
  对下游 (L_b, n_b), L_b > L_a:
    gate_row = Wg_{L_b}[n_b, :]  shape=[H]  (它从残差读出的方向)
  similarity = cos(down_col, gate_row)

注意:
  - 105 中 74 个在 L58/L59 没下游 → 实际可分析源 = 31 个
  - 残差进入下一层 MLP 前经 RMSNorm → 缩放不变, 用 cosine 仍合理
  - SwiGLU: 同时给 gate 和 up 算 cosine, 但 gate 主导 SiLU gating, 报 gate 为主
"""
import os, sys, json, struct, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"J:\amr")
MODEL_31B = ROOT / "models" / "gemma-4-31B-it-resharded"
POOL_PATH = ROOT / "neuron_transplant" / "outputs" / "cprime_pool_105.json"
OUT_DIR = ROOT / "neuron_transplant" / "outputs"

DEVICE = "cuda:0"
TOPK_PER_SOURCE = 30
HIDDEN = 5376       # 31B hidden_size
INTERMED = 21504    # 31B intermediate_size
N_LAYERS = 60

# safetensors raw read
DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

def open_index():
    with open(MODEL_31B / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        return json.load(f)["weight_map"]

class ShardReader:
    def __init__(self):
        self.wmap = open_index()
        self.cache = {}  # shard_name -> (hdr, hlen, path)
    def _open_shard(self, sn):
        if sn in self.cache:
            return self.cache[sn]
        p = MODEL_31B / sn
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            hdr.pop("__metadata__", None)
        self.cache[sn] = (hdr, hlen, p)
        return self.cache[sn]
    def read(self, key):
        sn = self.wmap[key]
        hdr, hlen, p = self._open_shard(sn)
        mm = hdr[key]
        s = 8 + hlen + mm["data_offsets"][0]
        sz = mm["data_offsets"][1] - mm["data_offsets"][0]
        with open(p, "rb") as f:
            f.seek(s); raw = f.read(sz)
        return torch.frombuffer(bytearray(raw), dtype=DTYPE_MAP[mm["dtype"]]).reshape(mm["shape"])


def main():
    # 1. 加载 105 池
    pool = json.load(open(POOL_PATH, encoding="utf-8"))
    print(f"[load] {len(pool)} sources from {POOL_PATH.name}", flush=True)

    # 按层组织源神经元
    by_layer = defaultdict(list)  # L_a -> [(idx_in_pool, n_a, meta), ...]
    for i, src in enumerate(pool):
        by_layer[src["layer"]].append((i, src["neuron"], src))

    # 没下游的(L58/L59)
    no_downstream = sum(1 for L in by_layer if L >= N_LAYERS - 1)
    print(f"  source layers: {sorted(by_layer.keys())}")
    print(f"  sources with downstream (L_a < {N_LAYERS-1}): "
          f"{sum(len(v) for L,v in by_layer.items() if L < N_LAYERS-1)}/{len(pool)}", flush=True)

    reader = ShardReader()

    # 2. 抽取 105 个源的 down_col → [105, HIDDEN]
    print("\n[phase 1] 抽 down_col …", flush=True)
    down_cols = torch.zeros(len(pool), HIDDEN, dtype=torch.float32)
    for La in sorted(by_layer.keys()):
        items = by_layer[La]
        Wd = reader.read(f"model.language_model.layers.{La}.mlp.down_proj.weight")  # [H, I]
        Wd = Wd.to(DEVICE).float()
        for idx_pool, n_a, _ in items:
            down_cols[idx_pool] = Wd[:, n_a].cpu()
        del Wd; torch.cuda.empty_cache()
        print(f"  L{La}: read {len(items)} down cols", flush=True)

    # 归一化源
    down_norm = down_cols.norm(dim=1, keepdim=True).clamp_min(1e-9)
    down_unit = (down_cols / down_norm).to(DEVICE)  # [105, H]
    print(f"  down_unit shape={tuple(down_unit.shape)}, "
          f"avg ||down_col||={down_norm.mean().item():.4f}", flush=True)

    # 3. 扫描下游层
    print("\n[phase 2] 扫描下游 gate_proj 和 up_proj …", flush=True)
    # 输出: 每个源 → topK 下游 (L_b, n_b, cos_gate, cos_up)
    results_gate = [[] for _ in range(len(pool))]   # list of (cos, L_b, n_b)
    results_up   = [[] for _ in range(len(pool))]

    t0 = time.time()
    for Lb in range(1, N_LAYERS):
        # 哪些源能影响 L_b? L_a < L_b 的
        upstream_idx = []
        for La in sorted(by_layer.keys()):
            if La >= Lb: break
            for idx_pool, _, _ in by_layer[La]:
                upstream_idx.append(idx_pool)
        if not upstream_idx:
            continue

        idx_t = torch.tensor(upstream_idx, device=DEVICE)
        sub_down = down_unit.index_select(0, idx_t)  # [k, H]

        Wg = reader.read(f"model.language_model.layers.{Lb}.mlp.gate_proj.weight")  # [I, H]
        Wu = reader.read(f"model.language_model.layers.{Lb}.mlp.up_proj.weight")    # [I, H]
        Wg = Wg.to(DEVICE).float(); Wu = Wu.to(DEVICE).float()
        Wg_norm = Wg.norm(dim=1, keepdim=True).clamp_min(1e-9)
        Wu_norm = Wu.norm(dim=1, keepdim=True).clamp_min(1e-9)
        Wg_unit = Wg / Wg_norm
        Wu_unit = Wu / Wu_norm

        # cosine = sub_down @ Wg_unit.T  → [k, I]
        cos_gate = sub_down @ Wg_unit.T  # [k, I]
        cos_up   = sub_down @ Wu_unit.T  # [k, I]

        # 对每个源取 top-K, abs(cos) 大的 (正负都重要)
        absg = cos_gate.abs()
        absu = cos_up.abs()
        K = TOPK_PER_SOURCE
        vals_g, ids_g = absg.topk(K, dim=1)
        vals_u, ids_u = absu.topk(K, dim=1)

        # 写回 (带符号)
        for ki, idx_pool in enumerate(upstream_idx):
            for j in range(K):
                nb = int(ids_g[ki, j])
                results_gate[idx_pool].append((float(cos_gate[ki, nb]), Lb, nb))
                nb2 = int(ids_u[ki, j])
                results_up[idx_pool].append((float(cos_up[ki, nb2]), Lb, nb2))

        del Wg, Wu, Wg_unit, Wu_unit, cos_gate, cos_up; torch.cuda.empty_cache()
        if Lb % 5 == 0 or Lb == N_LAYERS - 1:
            elapsed = time.time() - t0
            print(f"  L{Lb}: {len(upstream_idx)} upstream sources scanned, "
                  f"elapsed={elapsed:.1f}s", flush=True)

    # 4. 整理 + 保存
    print("\n[phase 3] 整理 + 保存 …", flush=True)
    # 对每个源,聚合所有下游, abs(cos) 取 top
    final = []
    for i, src in enumerate(pool):
        # gate
        rg = sorted(results_gate[i], key=lambda x: -abs(x[0]))[:TOPK_PER_SOURCE]
        ru = sorted(results_up[i], key=lambda x: -abs(x[0]))[:TOPK_PER_SOURCE]
        final.append({
            "src_rank": src["rank"],
            "src_layer": src["layer"],
            "src_neuron": src["neuron"],
            "src_group": src["source_group"],
            "has_downstream": src["layer"] < N_LAYERS - 1,
            "top_gate_readers":
                [{"L": Lb, "n": nb, "cos": round(c, 4)} for c, Lb, nb in rg],
            "top_up_readers":
                [{"L": Lb, "n": nb, "cos": round(c, 4)} for c, Lb, nb in ru],
        })

    # 全局汇总: 哪些 (L_b, n_b) 频繁充当多个源的 reader (top-3 各自的下游)
    hub_count_gate = defaultdict(lambda: [0, []])  # (L,n) -> [count, [src_ids]]
    hub_count_up   = defaultdict(lambda: [0, []])
    for entry in final:
        for r in entry["top_gate_readers"][:3]:
            key = (r["L"], r["n"])
            hub_count_gate[key][0] += 1
            hub_count_gate[key][1].append(
                f"L{entry['src_layer']}#{entry['src_neuron']}({entry['src_group']})"
            )
        for r in entry["top_up_readers"][:3]:
            key = (r["L"], r["n"])
            hub_count_up[key][0] += 1
            hub_count_up[key][1].append(
                f"L{entry['src_layer']}#{entry['src_neuron']}({entry['src_group']})"
            )

    hubs_gate = sorted(
        [{"L": k[0], "n": k[1], "count": v[0], "src_list": v[1]}
         for k, v in hub_count_gate.items() if v[0] >= 2],
        key=lambda x: -x["count"]
    )[:50]
    hubs_up = sorted(
        [{"L": k[0], "n": k[1], "count": v[0], "src_list": v[1]}
         for k, v in hub_count_up.items() if v[0] >= 2],
        key=lambda x: -x["count"]
    )[:50]

    out = {
        "meta": {
            "n_sources": len(pool),
            "n_sources_with_downstream": sum(1 for x in final if x["has_downstream"]),
            "topk_per_source": TOPK_PER_SOURCE,
            "method": "cos(down_col, gate_row) and cos(down_col, up_row), abs-ranked",
            "hidden": HIDDEN, "intermediate": INTERMED, "n_layers": N_LAYERS,
        },
        "per_source": final,
        "hub_readers_gate": hubs_gate,
        "hub_readers_up": hubs_up,
    }
    out_path = OUT_DIR / "downstream_links_105.json"
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[save] {out_path}", flush=True)

    # 简短 stdout 摘要
    print("\n========== TOP HUB READERS (gate-side, count ≥ 2 sources) ==========")
    for h in hubs_gate[:20]:
        print(f"  L{h['L']}#{h['n']:<5d}  count={h['count']}  "
              f"srcs={h['src_list'][:3]}")

    print("\n========== TOP HUB READERS (up-side, count ≥ 2 sources) ==========")
    for h in hubs_up[:20]:
        print(f"  L{h['L']}#{h['n']:<5d}  count={h['count']}  "
              f"srcs={h['src_list'][:3]}")

    print(f"\n[Done] total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
