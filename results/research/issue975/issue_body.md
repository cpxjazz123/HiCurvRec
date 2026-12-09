## 背景：#973 三次 span 367，种子设了但没有真正锁死确定性

`#973` 的纯 TIGER `base_rq` 单卡 3 次：**2,029 / 1,662 / 1,801**，span **367**；三次 SID 各不相同（`27659308` / `96ef3bd3` / `900f98ce`），说明分叉发生在 **Stage2 训练本身**，不是单纯评估噪声。

代码审计已发现明确的非确定性开关：

- **Stage2**（`baseline/TIGER_2018_base_rq/train_rqvae.py`）：
  - `torch.use_deterministic_algorithms(True, **warn_only=True**)`：只警告、不强制；
  - `torch.set_float32_matmul_precision("high")`：允许 TF32；
  - `DataLoader(shuffle=True)` **没有显式 `torch.Generator`**；
  - VQ 的 `argmin`、Sinkhorn 的 `argmax` 在 CUDA 上平局 tie-break 不保证稳定；
  - 1000 epochs 的码本分配会放大任意微小浮点差异。
- **Stage3**（`stage3_T5Train/train_HG-Rec.py`）：
  - 默认 **`FAST=True`**，显式 `use_deterministic_algorithms(False)`、`cudnn.deterministic=False`、`cudnn.benchmark=True`；
  - beam search 的 tie-break 是稳定的，但 T5 训练本身在 FAST 下非确定性。

本 Issue 的目标：**尽可能关掉所有可控随机源，交付一个可复用的确定性 TIGER `base_rq` 基线框架，并跑 3 次验证结果尽可能接近（目标逐位一致）。**

## 任务

### 1. 确定性审计（先做，不训练）
逐项审计并记录状态（fixed / inherent / accepted）：
- Python `random`、NumPy、PyTorch CPU/CUDA、`PYTHONHASHSEED`；
- `torch.use_deterministic_algorithms(True)`（去掉 `warn_only`）、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`cudnn.deterministic=True`、`benchmark=False`、`matmul_precision("highest")`（关 TF32）；
- `DataLoader`：显式 `torch.Generator`、`worker_init_fn`、`num_workers=0`、shuffle 顺序与首 batch 索引哈希；
- 模型初始化、KMeans（`random_state=42`、`n_init`/`algorithm` 固定）、dropout、VQ `argmin` / Sinkhorn `argmax` / `topk` 的 tie-break、`index_add`/`scatter_add`、SVD/eigh 驱动；
- Stage3：`FAST=False` 或新增 `DETERMINISTIC` 模式，T5 dropout/attention/DataLoader/beam 的种子与稳定 tie-break；
- 记录所有 `use_deterministic_algorithms` 的 warning，逐条处理或标注为硬件/库固有限制。

### 2. 实现（独立校准树，不改机制）
- 从 `stage2_RQ-VAE/baseline/TIGER_2018_base_rq` 复制到 `stage2_RQ-VAE/TIGER_2018_base_rq_deterministic_calib_rq`；**不覆盖** `TIGER_2018_base_rq` 与 `#973` 的校准树。
- 只加确定性 plumbing：seed 覆盖、DataLoader 独立 generator、严格 deterministic flags、稳定的 tie-break、Stage3 确定性模式；**`model/*.py` 逐字节一致**；超参、损失、评估协议不变。
- 记录 `ADAPTER_DIFF`、逐文件 SHA-256、基线 Git SHA；提供可复用的启动入口/配置（`--deterministic` 或环境变量）。

### 3. Phase A：短跑同 seed 复现（快速门）
- 同 seed 跑 **2 次 10-epoch Stage2**（只为确定性诊断，不作为正式结果）；
- 要求：loss 曲线逐位一致、码本分配哈希一致、checkpoint/SID 哈希一致；
- 若不一致：输出 `DIVERGENCE.md`，定位第一个分叉的 op（前向/反向/优化器/分配），修复后重跑；若确为硬件/库固有限制，明确记录并给出替代方案（CPU fallback / 确定性算法）。

### 4. Phase B：3 次完整基线 + 复现验证
- **3 次 1000-epoch Stage2**（同 seed、同配置）→ Stage3（150 epochs、beam 20、同轮 trace）→ Stage4 → R2；
- 目标：**三次 SID 逐位相同、hits/R@10 完全相同**；
- 若无法逐位：给出最小可达 span（目标 ≤10 hits），并逐项列出残余非确定性来源；
- 对照 `#973` 的 span 367，报告改善幅度；
- 3 次结果分别归档 R2，报告 Stage4 PASS。

## 验收

1. `DETERMINISM_AUDIT.md`：所有随机源逐项列出，状态为 fixed/inherent/accepted，含代码位置与证据；
2. Phase A：2 次 10-epoch 同 seed **逐位一致**（loss/码本/SID）；若不一致，`DIVERGENCE.md` 必须给出第一个分叉点与修复或固有限制说明；
3. Phase B：3 次完整基线结果；目标 SID/指标逐位一致；否则 span ≤10 且残余来源清单完整；
4. 交付可复用的确定性 `base_rq` 框架代码与启动说明；`model/*.py` 零 diff；
5. Stage4 PASS、R2 归档；
6. 报告中写明确定性模式的运行时间代价（vs `FAST=True`）。

## 边界

- **本 Issue 是基础设施修复，不是机制候选**；允许 3 次基线重复运行，仅用于确定性验证，仅限冻结 `base_rq`，不做多 seed/消融/候选重训；
- 不改模型、损失、超参、评估集、SID 准入或 Stage3 协议；`model/*.py` 逐字节一致；
- 不覆盖 `TIGER_2018_base_rq` 与 `#973` 的校准树/结果；
- 若严格确定性导致不可接受的性能代价，交付“最佳可达”模式并量化 trade-off，不伪造逐位一致。

## 备注

- 这是 `#973` 的直接后续：先把“同 seed 结果差 367”这个基础问题解决，后续候选的单次判定才有意义；
- 完成后，后续基线校准可复用同一确定性入口；若 Strict 模式的 span 仍不可忽略，则所有 `S_single` 判定必须同时报告 span。
