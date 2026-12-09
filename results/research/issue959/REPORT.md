# Issue #959 — PAT（TIGER_2018_pat_rq）实现与 v2 对齐

日期：2026-12-09。论文：arXiv:2612.08742v1（`reprodce_data/md/25_PAT.md`）。
范围：新 ARM 实现、机制测试、1-epoch `scale_audit`、50-epoch `dynamics_sentinel`、
`genrec.alignment/2` 证据。**未启动正式 1000-epoch Stage2 / Stage3。**

## 1. ARM 与实现

树：`stage2_RQ-VAE/reproduce/TIGER_2018_pat_rq/`（commit `88fea060b56f`）。

- RQ-VAE 核心来自冻结基线 `baseline/TIGER_2018_base_rq`：硬最近邻、逐层残差、
  STE、commitment/codebook、3×256×32 码本、KMeans 初始化、SID 导出均未改。
- `pat.py`：逐层 EMA `E_{l,k}`（初始 `1/M`，`rho=2^{-|B|/|I|}`，readout L1 归一化）、
  Top-`K_c` 软分配 `q=softmax(-d/(s_l τ))`、`b=log(sg(E)/(1/M))`、
  `L_tokenizer=L_base+λ·L̂_pop`。
- 训练步频：per mini-batch `optimizer.step()`/`scheduler.step()`；
  `total_steps=EPOCHS*len(loader)`、`warmup_steps=WARMUP_EPOCHS*len(loader)`。
- 数据侧新增：`pop_i` 由 `train.parquet` 的 `target` 交互频次统计并做均值归一化
  （`Σ_i pop̄_i=|I|`）；loader 同时给出 item id 供 PAT 索引。

参数（`config/train_config.json`）：`LR=1e-3`（论文 AdamW）、`PAT_LAMBDA=1e-5`、
`PAT_TAU=1.0`、`PAT_KC=32`。论文只披露搜索网格（λ∈{1e-7..1e-4}、τ∈{0.5..2.0}），
未披露最优点、`K_c` 与 `s_l` 定义；取网格几何中点/中位数与 `K_c=M/8`，
`s_l` 取该层 batch 距离矩阵均值，全部在证据中登记为 adaptation 假设。

## 2. 机制测试

命令：`genrec_env_v2/bin/python3.9 -m pytest tests/test_pat.py -q` → **7 passed**。

覆盖：EMA 更新与半衰期（H=8 时初始质量减半）、Top-`K_c` 支撑与 `τ→0` 退化为硬选码、
`sg(E)` 无梯度而 encoder 有非零梯度、`λ=0` 与基线逐位一致（state_dict 全等）、
per-batch 步数、`forward_with_latent` 与 `forward` 等价、配置常量。

## 3. 1-epoch scale audit

`results/research/issue959/scale_audit.json`（real entry，单卡，global batch 4096）：

| 项 | 值 |
|---|---|
| steps/epoch | 3（per-batch） |
| losses | reconstruction `5.035e-4`、quantization `2.112e-5`、pat_pop `1.042e-6` |
| grad share | reconstruction `1.0004`、quantization `0.0189`、pat_pop `0.0018` |
| collision after 1 epoch | `0.0354` |
| active codes | `[256, 255, 255]` |
| reload differing items | `0` |

PAT 是辅助项且占比 0.18%，不触发辅助项主导规则；`normalization_checked=true`。

## 4. 50-epoch dynamics sentinel

`results/research/issue959/dynamics_sentinel.json`：collision `0.0546`、
active codes `[205, 151, 256]`、`K_eff_per_level=[23.93, 2.06, 1.40]`、
checkpoint reload `differing_items=0`。流行度加权 token 熵 `[4.897, 4.067, 5.286]`，
top-20% share `[0.578, 0.889, 0.450]`。Level-1 活跃码 151/256、top-20 share 0.889
仍偏高，记录为观察项；未触发 `collision>0.40` 或 `K_eff≤1.1` 的退化闸门。

### 4.1 哨兵首轮坍缩与最小修复（如实记录）

- 首轮 `s_l` 取“每个商品最近距离的 batch 均值”：epoch 50 collision `0.771`、
  active codes `[46, 69, 227]`、`K_eff=2.63`。码本死亡时最近距离收缩，
  `s_l` 随之收缩，softmax 梯度放大，形成阻碍恢复的反馈。
- 最小修复：`s_l` 改为该层 batch **全距离矩阵均值**（稳定层级统计）。
  修复后 50-epoch：collision `0.055`、active codes `[205,151,256]`、`K_eff=1.40`。
- 对照：同一树 `PAT_LAMBDA=0`（`results/research/issue959/control_no_pat/`）
  50 epoch collision `0.143`。基础优化配方本身在 epoch 10–15 出现瞬态坍缩后恢复；
  PAT 首轮修复前未能恢复，修复后 50 epoch 已低于对照。
- 首轮/对照指标保留在 `diag_grad.json`、`control_no_pat/`，未删除。

## 5. v2 对齐证据与审计

证据：`results/research/issue354/mechanism_evidence/TIGER_2018_pat_rq/alignment/
d238fb4537c9__8fb1f135e1ef__issue959.json`（`genrec.alignment/2`，
`adaptation_level=approximate_adaptation`，四键参数表、`scale_audit`、
`dynamics_sentinel`、7 条真实路径 behaviour 全部 `passed=true`）。

`ACCEPTANCE.json` 的 `mechanisms` 已登记 PAT（`TIGER_2018_pat_rq`，
`arXiv:2612.08742v1`）。

审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .`
→ **ALIGNED (23/23)**，`UNVERIFIED 0`。`#958` 向 `SOURCES.md` 追加行 25–28
使 8 份旧证据的 `SOURCES.md` 哈希失效；本次仅把该活索引的哈希更新到当前值
（`SOURCES_HASH_REFRESH.json`），其 md/code 引用与 verdict 未改。

## 6. 约束

未启动正式 1000-epoch Stage2、未启动 Stage3、未修改基线或其他 ARM；
所有诊断均为单卡短程运行，结果仅用于对齐证据。
