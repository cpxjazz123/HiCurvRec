# Issue #790 — AdaSID 机制实施与对齐

## 结论

**ALIGNED。** AdaSID 的论文机制已在候选树真实 RQ-VAE 路径上实现，并通过同输入/同权重/同上游梯度的独立数值与梯度对照、1-epoch 真实入口冒烟和 checkpoint 重载导出回归。`audit_ten.py` 当前结果：**ALIGNED 17/17，MISALIGNED 0，UNVERIFIED 0**。

本 Issue 未启动正式 Stage2（1000 epoch）或 Stage3 训练。

## 候选身份

| 项 | 值 |
|---|---|
| 树 | `stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq` |
| 实施提交 | `57d75ad79b8817858abe7bad2ae22cb161c1f2e4` |
| source_digest | `1156a3242740f89148a3f5fbe65b4169853c309497ae3ff4e3440d473ec89efc` |
| config_sha256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| 论文 | arXiv:2604.23522v1 · `reprodce_data/md/18_AdaSID.md` |
| 官方代码 | 无（`SOURCES.md` 登记） |

## 实现映射

| 论文机制 | 代码 |
|---|---|
| `o_ij = Σ_l I[s_i^l=s_j^l]`，`P={i<j,o_ij>0}` | `adasid.py:60-80` |
| 余弦距离、基础 hinge、full/partial margin | `adasid.py:84-91` |
| `g_ij = I[sim_ij >= eta[o_ij]]` | `adasid.py:94-107` |
| `κ_ij`、`c_ij`、有界单调 `a_ij` | `adasid.py:110-119` |
| `tau`、`λ_col`、`λ_cf` | `adasid.py:122-133` |
| `L_col^ada`（按 batch N 归一） | `adasid.py:136-171` |
| quantized 表示上的 InfoNCE `L_cf` | `adasid.py:174-186` |
| 冻结协同教师 + 固定 32→64 正交投影 | `adasid.py:189-236` |
| 真实训练入口接线 / 逐步 schedule | `train_rqvae.py:284, 338-350` |
| 可选返回 `z`、`quantized`，默认 4-tuple 不变 | `model/model.py:26-39` |

## 对齐行为（全部 passed）

| 行为 | 结果 |
|---|---|
| 重叠深度与候选集合 vs 独立循环参考 | exact |
| 余弦 hinge + 语义门控 vs 标量参考 | max error 0 |
| `g_ij=1` 时碰撞项与梯度严格为 0 | loss 0, grad 0 |
| 保留带（cos=0.25, full overlap）碰撞项非零 | loss > 0, grad 非零 |
| `c_ij` 与 `a_ij` 有界单调 | exact |
| `λ_col/λ_cf` 与 `tau` 边界 | exact |
| quantized 表示 InfoNCE | max error 0 |
| 总损失与 encoder/quantized 梯度 vs 独立 autograd | max error 0 |
| 真实 RQVAE 前向 + encoder/codebook 梯度 | 均非零 |
| 1-epoch 真实入口 + checkpoint 重载导出 | 9,922 行，`differing_items=0` |
| 专项测试套件 | 12 passed |

## 1-epoch 冒烟

- 命令：`python3.9 results/research/issue790/run_smoke.py`
- 集群：单卡 A100，`world_size=1`，batch 4096，seed 42，frozen config。
- 结果：`train_items=9892`，`all_items=9922`，导出 `rows=9922`，`differing_items=0`，`collision=0.035779`。
- checkpoint SHA-256：`e335c5261f1482c5168e3c2daf9dced0d979a7fb687d200899b25d8d8ee74362`
- SID SHA-256：`1c1e55a39136fdc260e2021b3253fd363d9d666001d863b89a21d3e50f6a813c`
- 首轮 `g_mean=1.0`、`L_col=0`（语义门控在该 batch 上全部放松）；这是论文门控在真实初始表示上的记录，不作为效果结论。控制样例已证明保留带内 `L_col>0`。

## 论文未给值处的适配假设

论文 Implementation Details 在候选值处截断；以下选择均记录在 `adasid.py` 与证据 JSON：

1. `ETA=(0.18,0.24,0.30)`：论文第一组候选向量。
2. full/partial margin `0.8/0.5`：论文未打印 `m_ij`，取自引用的 prior overlap-aware regularizer（QuaSID）。
3. `a(c)=f_min+(f_max-f_min)(1-exp(-αc/d_max))`，`f_min=1`、`f_max=2.0`（论文候选下界）、`d_max=4096/256=16`、`α=1`。
4. `λ_col_min=0.1`、`λ_cf_max=0.1`：论文只规定形状与非零 floor；取发布基线协同系数。
5. `T_start=1, T_end=EPOCHS`：把论文的 step schedule 缩放到本冻结 1000-step 预算。
6. `L_col` 采用论文 sum 除以 batch size `N` 的 per-item reduction，保持与重建/量化项同尺度。

## 证据

- 对齐证据：`results/research/issue354/mechanism_evidence/TIGER_2018_adasid_rq/alignment/57d75ad79b88__00ed04f4b50e__issue790.json`
- 冒烟：`results/research/issue790/SMOKE.json`
- 测试日志：`results/research/issue790/PYTEST.log`
- 审计：`results/research/issue790/AUDIT.json`
- 复算：`python3.9 results/research/issue790/build_evidence.py`；`python3.9 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .`
