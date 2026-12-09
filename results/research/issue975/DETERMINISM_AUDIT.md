# Issue #975 DETERMINISM_AUDIT — TIGER base_rq 随机源逐项审计

状态口径:**fixed**(已消除)、**inherent**(库/硬件固有,不能在不改模型的前提下消除)、**accepted**(记录并接受)。

## Stage2(`baseline/TIGER_2018_base_rq/train_rqvae.py`)

| 随机源 | 基线状态 | 校准树处理 | 状态 |
|---|---|---|---|
| Python `random` | `set_seed` 播种 | 保留 | fixed |
| NumPy 全局 RNG | `set_seed` 播种 | 保留 | fixed |
| PyTorch CPU RNG | `set_seed` 播种 | 保留 | fixed |
| CUDA RNG | `manual_seed_all` | 保留 | fixed |
| `PYTHONHASHSEED` | 未设置 | 训练入口模块导入时 `setdefault("42")`;子进程继承 | fixed(主进程需由启动器设置,见下) |
| `torch.use_deterministic_algorithms` | `True, warn_only=True`(只告警) | **改为严格 `True`** | fixed |
| TF32 matmul / cuDNN | `set_float32_matmul_precision("high")` | `allow_tf32=False` ×2,`"highest"` | fixed |
| cuBLAS workspace | 未设置 | 入口在 `import torch` **之前** `CUBLAS_WORKSPACE_CONFIG=:4096:8` | fixed |
| cuDNN deterministic / benchmark | True / False | 保留并显式 | fixed |
| DataLoader shuffle | `shuffle=True`,无 generator | 显式 `torch.Generator().manual_seed(SEED+rank)` | fixed |
| `worker_init_fn` | 无 | 增加确定性 worker 播种(当前 `NUM_WORKERS=0`) | fixed |
| KMeans 码本初始化 | `KMeans(n_clusters=..., n_init="auto")` **无 `random_state`** | 在 trainer 内 patch `model.layers.KMeans` 为 `random_state=SEED, n_init=<固定>, algorithm="lloyd"`(**`model/*.py` 逐字节不变**) | fixed |
| VQ `argmin` tie-break | CUDA `argmin` | 同输入下确定性;输入由前向决定 | accepted |
| Sinkhorn `argmax` / `topk` | `VQ_TYPE="vq"` 路径未使用 | 不激活 | accepted |
| `index_add` / `scatter_add` | 模型未使用(仅 `F.embedding` gather) | 实测 backward 逐位一致 | fixed |

## Stage3(`stage3_T5Train/train_HG-Rec.py`)

| 随机源 | 状态 | 处理 |
|---|---|---|
| 模块级 `use_deterministic_algorithms(True, warn_only=True)` | 基线只告警 | 确定性模式改为严格 `True` |
| `FAST=True` | 训练期关闭 deterministic、开 cuDNN benchmark | 确定性模式强制 `FAST` 关闭(不改全局默认) |
| `torch.compile` | `COMPILE=True` | 确定性模式关闭 compile |
| T5 dropout / attention | 由 `set_seed` 播种;同输入下确定性 | fixed(需实测) |
| beam search tie-break | 已稳定 | fixed |

## 已定位的真实根因

Phase A 第一次对比:模型初始化与首个 batch 哈希一致,但 10-epoch loss 从第 1 个 epoch 起差 `6.7e-8`。
逐项定位发现:

1. **cuBLAS workspace**:进程内 `os.environ` 设置必须在 `import torch` 之前才生效;smoke 脚本曾先
   `import torch`,导致 workspace 未应用。修正后交叉进程 matmul 前向/反向逐位一致。
2. **KMeans 无 `random_state`**:`model/layers.py` 的 `KMeans(n_init="auto")` 在独立进程间给出不同
   中心(实测 3 次哈希不同),是 epoch-1 分叉的确切来源。校准树通过替换 `model.layers.KMeans` 绑定
   固定 `random_state=SEED`(model 文件零改动)。

## 运行时代价

- Stage3 确定性模式关闭 `torch.compile` 后,实测第 1–10 epoch 约 **17 s/epoch**(`cumulative_time_s`
  `27.6 → 181.9`);CLAUDE §0 记录的 `FAST=True + compile` 为 `6.65 s/epoch`。即单次 150-epoch
  Stage3 约 **2.5×** 时间,尚未计 eval/生成阶段。
- Stage2 确定性模式强制 CPU BLAS 单线程与严格 deterministic;训练主要在 GPU,KMeans 单线程代价约
  数十秒,相对 1000-epoch(约 5–6 min)可接受。
- 若后续需要吞吐,可在保留 SID 确定性的前提下去掉 Stage3 deterministic 标记(Stage3 只影响 hits,
  SID 由 Stage2 决定),两者 trade-off 已在 `REPORT.md` 记录。
