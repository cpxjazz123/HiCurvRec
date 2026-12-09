# Issue #987 MCP_DETERMINISM_AUDIT — 两条 MCP 启动路径的随机源审计

状态:**fixed**(已消除)/**inherent**(库/硬件固有)/**accepted**(记录并接受)/**pending**(本 Issue 待接入)。

## 1. Stage2(`stage2_start`)

| 项 | 代码位置 | 现状 | 状态 |
|---|---|---|---|
| MCP 服务器是否预导入 torch | `tools/genrec-mcp/server.py` 模块级无 `import torch`;仅子进程脚本与探测命令导入 | 服务器本身不污染 cuBLAS | 事实 |
| worker → 训练进程 | `server.py::stage2_worker_main` → `tools/research/stage2/launcher.py::launch`(subprocess/torchrun) | 训练在 **fresh 子进程**;env 可生效 | 事实 |
| `CUBLAS_WORKSPACE_CONFIG` | `server.py::stage2_child_env`(344)只设 `GENREC_STAGE2_MODE`/`CUDA_VISIBLE_DEVICES` | **未设置** | pending |
| `OMP/OPENBLAS/MKL_NUM_THREADS` | 同上 | **未设置**;sklearn KMeans OpenMP 归约跨进程不逐位 | pending |
| `PYTHONHASHSEED` | 同上 | **未设置** | pending |
| 树内 `set_seed` | 各树 trainer | `use_deterministic_algorithms(True, warn_only=True)`、`matmul_precision("high")` | pending(需在 set_seed 后二次锁定) |
| `KMeans` 码本 | `model/layers.py::VQLayer.init_codebook` | `KMeans(n_init="auto")` 无 `random_state` | pending(需 bootstrap 全局工厂 + 线程限制) |
| DataLoader shuffle | 各树 trainer | `shuffle=True` 无显式 generator | pending |
| 准入 smoke | `checks.py::check_entry` 在子进程 runpy 执行 entry | 只用于准入,不决定正式阶段结果 | accepted |
| 训练入口 wrapper | `launcher.py` 直接执行树 entry | 无严格 deterministic bootstrap | pending |

## 2. Stage3(`stage3_start`)

| 项 | 代码位置 | 现状 | 状态 |
|---|---|---|---|
| harness 子进程 env | `server.py` `_warm_launch`/`stage3_parent` env | 未设置 `GENREC_DETERMINISTIC` | pending |
| trainer 确定性模式 | `stage3_T5Train/train_HG-Rec.py`(#975 新增) | 支持 per-arm `DETERMINISTIC` 标记或 `GENREC_DETERMINISTIC=1`;默认仍 `FAST=True` | fixed(机制就绪),MCP 未接线 |
| `FAST`/`compile` | trainer 常量 | 默认 `FAST=True`、`COMPILE=True` | pending(默认策略待切换) |
| status 字段 | `stage3_status` | 不报告 deterministic/FAST/compile | pending |
| beam/trace | trainer | 稳定 | accepted |

## 3. 已有可复用件(#983)

- `tools/research/determinism/core.py`:`seed_everything`、`strict_determinism`、`make_loader_generator`、
  `worker_init_fn`、`kmeans_factory`、KMeans fit 的 `threadpoolctl` 限制;
- `tools/research/determinism/run_det.py`:fresh 进程、`import torch` 前设置 env、导入树 entry、
  10-epoch 诊断入口。**该件目前只服务 reproduce 队列的诊断,不在 MCP 正式启动路径上。**

## 4. 结论

MCP 当前两条路径都**未接入** #975 的确定性修复:Stage2 子进程 env 缺 cuBLAS/OpenMP/PYTHONHASHSEED,
训练树内的 `set_seed` 会重新放宽 deterministic/TF32,KMeans 无种子;Stage3 默认 `FAST=True + compile`。
按 #987 的验收,这些项必须由 MCP bootstrap 修复或 fail-closed,当前均未满足。
