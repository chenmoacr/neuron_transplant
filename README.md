# neuron_transplant — 跨模型表征迁移实验

> 把 Gemma 4 31B-it 的功能性 MLP 神经元通过最小二乘 hidden-space 桥**移植**到 Gemma 4 E2B-it，验证"深度批评能力"是否可迁移。

详细技术报告见 [`article/article.md`](article/article.md)（含 5 张实验图）。

---

## 核心结论（TL;DR）

1. **跨模型表征迁移可行**：通过共享 tokenizer + 最小二乘解构造一个 5376→1536 的通用 hidden-space 线性映射 Y，可以把 31B 任意权重向量翻译到 E2B 空间——绕开了 Function Vectors 论文证明的 vocab-projected lossy bridge
2. **不是所有神经元都可迁移**：从 31B 候选池 105 个里，经 v32 类型学过滤 + DoM 双轴同正 + 强信号三重过滤，仅剩 **11 个**值得移植（约 10%）
3. **Opus 风格量化评分（N/10）能跨模型传递**：在 5 个 lit prompt 测试上，baseline 5/5 全 0，注入 ACM_v3 后 3/5 出现——这是 baseline 完全没有的能力涌现
4. **能力 ≠ 风格**：ACM 不是均匀加深批评深度，而是把模型拉向"带量化评分的中度结构化批评"这一固定锚点；E2B 本身的容量限制 + RLHF 强约束让 ACM 只能做风格对位，无法做"化腐朽为神奇"的能力跃升
5. **稳定窗口窄**：α ∈ (0, 0.5]，α ≥ 1.0 触发崩坏（α=1.0 立刻 eos / α=2.0 中英混乱）

5 张关键实验图：

| 图 | 主题 |
|---|---|
| `figures/fig1_v32_layer_distribution.png` | 31B 全 60 层 1.29M 神经元 v32 分类分布 |
| `figures/fig2_theta_depth_hourglass.png` | DoM 双轴 θ 在 60 层的强度沙漏分布 + 同号率 |
| `figures/fig3_acm_v3_filter.png` | 105 池在 (θ_depth, θ_thought) 平面上 + 11 个 ACM_v3 高亮 |
| `figures/fig4_alpha_sweep.png` | ACM_v3 注入 E2B L11 的 α 稳定窗口 |
| `figures/fig5_5prompt_generalization.png` | 5 prompt baseline vs ACM 对照 + Opus 风格信号统计 |

---

## 目录结构

```
neuron_transplant/
├── README.md                        本文件
├── LICENSE                          MIT
├── requirements.txt                 依赖
├── article/
│   └── article.md                   完整技术报告 (知乎文章版)
├── figures/                         5 张配图 PNG
├── scripts/                         全部实验脚本 (按序号 01-45)
└── outputs/                         实验中间产物 (小 JSON / 文本输出)
    ├── cprime_pool_105.json         候选池: 105 个 31B 神经元 (含 layer/neuron/source_group)
    ├── acm_v3_depth_pool.json       三重过滤后保留的 11 个 ACM_v3 神经元
    ├── downstream_links_105_classified.json   28 对 functional→knowledge 链路
    ├── lisa_08_acmv3_ls_summary.json  α-sweep 总结
    ├── theta_depth_stats.json       DoM 双轴 60 层强度统计
    ├── acm_v3_ls_lit_sweep/         5 prompt 泛化验证输出 (baseline + ACM 各 5 篇)
    ├── lisa_0{1..8}*.txt            各阶段 lisa prompt 输出 (含 ACM_v2 G=114, ACM_v3 LS 各 α)
    └── ... (其他 JSON 中间产物)
```

`.gitignore` 排除了几个大文件：

- `chain_*.pt` (3 个，共 ~21 GB) — A800 上跑的完整 per-token MLP intermediate 激活，太大不开源
- `multi_qa_acts.pt`, `qa_diff_31b_GB01.pt`, `path_A_acts.pt`, `identity_style_clamp.pt`, `lora_intent_for_combined.pt` — 15-50 MB 区间，如需重跑实验可通过 `scripts/server_15*.py` `server_17*.py` `server_19*.py` 在 31B 上重新生成

---

## 脚本编号索引

按时间线和依赖顺序：

### 一、早期失败 (静态权重分析方向)

| 脚本 | 内容 |
|---|---|
| `01_select_candidates.py` | 从 L20-L26 选 16 个 functional_xl_strong |
| `02_extract_weights_targets.py` | 抽 31B weights + 用 E2B embed 还原成 mimic target |
| `03_build_amrcellm.py` | 构造 AmrCellMix init (16 neuron) |
| `04_inject_and_test.py` | 在 E2B L26 注入, sweep α, no-catastrophe test |
| `05_diagnose_activation.py` | 诊断 AmrCellMix 是否真激活神经元 |
| `06_match_e2b_known_to_31b.py` | 74 个 E2B 已知神经元在 31B 上找匹配 |
| `07_dump_3_typical.py` | L47#2809 / L50#6901 / L50#496 三个典型神经元 deep dive |
| `08_layer_analysis.py` | 31B L0-L59 functional 神经元层分布评分 |
| `09_amrcellmix_sweep.py` | N ∈ {16, 50, 500, 5000} × α ∈ {0, 0.1, 0.3, 1.0} sweep |
| `10_analyze_culprits.py` | 找楔形文字污染源 top-100 |
| `11_what_is_cuneiform.py` | 楔形文字子空间分析 |
| `12_transferable_filter.py` | 5-criteria 找 top-1000 transferable |
| `13_sweep_transferable.py` | transferable top-1000 sweep |
| `14_static_qa_diff.py` | 静态 token-frequency 差分 (失败) |
| `14b_static_qa_diff_clean.py` | + semantic token mask (仍是"高/相对"概念簇) |

### 二、服务器 forward (A800 80GB)

| 脚本 | 内容 |
|---|---|
| `server_15_qa_diff_31b.py` | GB01 anchor-based QA diff，hook 60 层 MLP intermediate |
| `server_16_dump_top_specs.py` | top 50 神经元的 31B vocab spec dump |
| `server_17_multi_qa_forward.py` | 10 个 QA × cross-task 激活，产物 `multi_qa_acts.pt` |
| `server_19_identity_style_clamp.py` | 因果验证：functional 单点零 ablation 输出几乎不变 |
| `server_23_path_A_forward.py` | path A forward, 8 QA × per-layer mean |
| `server_26_per_token_capture.py` | 完整 per-token MLP intermediate 保存 (产物 chain_*.pt 4-12GB) |

### 三、跨模型移植链路分析

| 脚本 | 内容 |
|---|---|
| `18_analyze_multi_qa.py` | cross-task lit vs code 分析 |
| `20_e2b_layer_logit_lens.py` | E2B logit lens, 看决策层 |
| `21_analyze_gb01_diff_both_signs.py` | GB01 diff 双符号分析 |
| `22_sweep_C_pool.py` | C 池 17 神经元 sweep |
| `24_analyze_8qa_full_diff.py` | 8 QA full diff, 构造 105 池基础 |
| `25_sweep_Cprime_pool.py` | C′ 池 105 神经元 sweep, 找稳定区 |
| `27_chain_analysis_skeleton.py` | chain 数据骨架分析 |
| `28_L55_driver_neurons.py` | L55 driver 神经元定位 |
| `29_L55_logit_lens_pos149.py` | Pos 149 logit lens |
| `30_L55_drivers_thought.py` | L55 driver 在 thought 任务上分析 |
| `31_L55_1889_full_analysis.py` | L55#1889 keystone 全维度分析 |
| `32_neuron_inventory.py` | 完整神经元 inventory |
| `33_build_D_pool_sweep.py` | D 池 16 cross-task universal sweep |
| `34_lisa_three_configs.py` | lisa 三配置 (baseline / D / Full) 对比 |
| `35_lisa_EF_pools.py` | E 池 30 + F 池 105 顺序跑 |
| `36_lora_clamp_amrcell_combined.py` | LoRA + clamp + ACM_v2 三技术组合 (失败) |

### 四、本项目核心 (ACM_v3 LS)

| 脚本 | 内容 |
|---|---|
| `37_static_downstream_link.py` | 105 池每个源神经元的下游 cosine 链路 |
| `38_classify_downstream_readers.py` | 下游 reader 用 v32 DB 反查 (找 functional→knowledge) |
| `39_ACM_v2_114_lisa.py` | ACM_v2 (105 + 9 knowledge = 114) 单 prompt 实验 |
| `40_dom_theta_depth.py` | DoM 双轴 θ_depth + θ_thought 计算 |
| `41_filter_acm_v3_depth.py` | 三重过滤生成 ACM_v3 11 神经元 |
| `42_ACM_v3_inject_L11.py` | ACM_v3 初版 (mean-bridge) 注入 L11, α-sweep (崩坏) |
| `43_ACM_v3_lstsq_logged.py` | **ACM_v3 LS 桥版** + streamer + RepetitionStop 三件套 |
| `44_lit_sweep_v3_LS.py` | 5 个 lit prompt × baseline/ACM 泛化验证 |
| `45_figures.py` | 5 张文章配图生成 |

### 五、SSH / 数据传输工具

| 脚本 | 内容 |
|---|---|
| `ssh_run.py` | 远程命令执行 (paramiko) |
| `ssh_upload.py` / `ssh_download.py` | SFTP 传输 |
| `fast_download*.py` / `download_chains.py` / `download_via_proxy.py` | chain pt 下载工具 |
| `decompress_chains.py` | chain pt 解压 |
| `server_shutdown.py` | 远程关机省钱 |

---

## 快速复现

```bash
git clone https://github.com/chenmoacr/neuron_transplant
cd neuron_transplant
pip install -r requirements.txt

# 1. 准备模型权重 (从 Hugging Face 各自下载)
# google/gemma-4-31B-it     (58 GB BF16, 需 A800 或 disk offload)
# google/gemma-4-E2B-it     (~6 GB BF16, RTX 3060 12GB 够用)
# 把模型路径改到 scripts 里的 MODEL_31B / MODEL_E2B 常量

# 2. 准备 v32 类型学 DB (1.29M 神经元几何分类)
# 见前置项目 neuron_typology, 产物 all_neurons_31b.db
# 或者用 scripts/32_neuron_inventory.py 自己跑

# 3. 复现 ACM_v3 核心实验 (本地 12GB GPU 就够)
python scripts/40_dom_theta_depth.py            # 计算 DoM 双轴
python scripts/41_filter_acm_v3_depth.py        # 三重过滤生成 ACM_v3 11 神经元
python scripts/43_ACM_v3_lstsq_logged.py        # LS 桥注入 + α-sweep
python scripts/44_lit_sweep_v3_LS.py            # 5 prompt 泛化验证
python scripts/45_figures.py                    # 5 张文章配图
```

服务器端 forward 脚本（`server_15*` 等）需要 80GB A800 或同等资源——以下三步是 ACM 候选池的最初来源，但小池子 ACM_v3 复现不需要重跑这一步（直接用 `outputs/cprime_pool_105.json` 即可）：

```bash
# 仅需 A800 一次性 forward (~15 元) → 生成核心 .pt 数据
python scripts/server_15_qa_diff_31b.py
python scripts/server_17_multi_qa_forward.py
python scripts/server_19_identity_style_clamp.py
```

---

## 关键设计要点

### 1. 最小二乘 hidden-space 桥

```python
# 一次性预计算 (5.3 秒)
G = embed_e2b.T @ embed_e2b                       # [1536, 1536]
λ = G.diag().mean() * 0.01                        # ridge ~2.44
Y = (embed_31b.T @ embed_e2b) @ inv(G + λI)       # [5376, 1536]

# 翻译任意 31B 权重
mimic_e2b = neuron_31b_weight @ Y                 # [1536]
```

物理意义：找 `v ∈ R^1536` 使 `v @ embed_e2b.T ≈ neuron_31b @ embed_31b.T` 在全部 262144 个 token 上 ridge-LS 最优——保留全 vocab 分数信息（不挑 top-K、不做 mean），等价于在 token embedding 上 ridge regression 学一个 31B→E2B hidden-space 线性映射。

### 2. AmrCellMix mini-SwiGLU

```python
class AmrCellMix(nn.Module):
    def __init__(self, hidden=1536, intermediate=11):  # intermediate = N_pool
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj   = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

参数量 11×1536×3×2 bytes = 101 KB BF16（vs E2B 单层 MLP 56 MB）。

### 3. 并行 patch 注入

```python
def amr_hook(mod, inputs, outputs):
    h = outputs[0]
    h_new = h + α * cell(rms_norm(h))   # additive parallel, not replace
    return (h_new,) + outputs[1:]

text_decoder.layers[11].register_forward_hook(amr_hook)
```

注入层 L11 = E2B 35 层的 L/3，对应 Function Vectors 论文（Todd et al. ICLR 2024）的"中前层 trigger"经验规则。

### 4. DoM 三重过滤

```python
# Rule 1: v32 类型干净
v32 ∈ {functional_token_focused, knowledge_strong, knowledge_topic}

# Rule 2: 双轴同正 (lit 和 thought 都比 code 强 = 真 depth, 非纯 lit-stylistic)
θ_depth   = mean(5 lit QA) − mean(2 code QA)  > 0
θ_thought = mean(thought QA) − mean(2 code QA) > 0

# Rule 3: 信号强度 (避免噪声)
|θ_depth| ≥ layer-p75  且 > 0.05
```

---

## 引用与致谢

理论基础：

- Marks & Tegmark, *The Geometry of Truth: Emergent Linear Structure in LLM Representation of True/False Datasets*, COLM 2024
- Todd et al., *Function Vectors in Large Language Models*, ICLR 2024

模型：Google DeepMind Gemma 4 31B / E2B

依赖项目：

- `amr_g31b` — 31B 离线静态架构分析
- `neuron_typology` — 1.29M MLP 神经元 v32 类型学 DB
- `amr_wtf` opus47code / identity_swap — 前置 E2B 因果实验

---

## License

MIT License — 见 `LICENSE`
