## 背景：#975 的确定性只落在校准树，MCP 启动路径还没有接上

`#975` 已把纯 TIGER `base_rq` 的确定性做到 **三次 SID/hits/checkpoint 逐位一致（span 0）**，但修复目前只在：

- `stage2_RQ-VAE/TIGER_2018_base_rq_deterministic_calib_rq` 的 trainer plumbing；
- Stage3 的 `DETERMINISTIC` 标记 / `GENREC_DETERMINISTIC=1` 模式（默认仍是 `FAST=True`）。

而 `tools/genrec-mcp/server.py` 启动**任意机制树**的 Stage2/Stage3 时，仍走旧的、非确定性的路径。`#983` 已经为 `reproduce/<ARM>` 队列做了 `tools/research/determinism/{core,run_det}.py`，但 **MCP 的 Stage2 worker 与 Stage3 harness 没有接入**。

本 Issue 的目标：把 #975 的确定性方法固化到 **Stage2/Stage3 MCP**，使得**任何机制树**通过 MCP 启动时默认进入确定性模式，得到与 #975 相同的复现结论；如果某棵树存在无法在不改模型的前提下消除的随机源，MCP 必须 **fail-closed** 或明确标注，而不是静默地跑非确定性训练。

## 任务

### 1. 审计 MCP 的两条启动路径
- `tools/genrec-mcp/server.py`：`stage2_start` / `stage2_child_env` / Stage2 worker（`/tmp/genrec-mcp/stage2_worker.py` 模板）与 `stage3_start` / Stage3 harness（`/tmp/genrec-mcp/run_stage3_param_<variant>.py` 模板）。
- 找出所有随机源进入点：MCP 进程是否已 `import torch`（决定 `CUBLAS_WORKSPACE_CONFIG` 是否失效）、子进程 env、树内 `set_seed`、`model.layers.KMeans`、自定义 KMeans、DataLoader、VQ/Sinkhorn、Stage3 `FAST`/`compile`/dropout/beam。
- 产出 `MCP_DETERMINISM_AUDIT.md`，逐项标注 fixed / inherent / accepted，并注明代码位置。

### 2. 通用确定性 bootstrap（不改任何树 `model/*.py`）
- 复用/扩展现有 `tools/research/determinism/core.py` 与 `run_det.py`（#983），新增 MCP 专用入口（如 `tools/genrec-mcp/deterministic_bootstrap.py`）。
- 在最外层 **fresh subprocess** 中、`import torch` **之前**设置：
  - `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`PYTHONHASHSEED=<seed>`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`；
- 在 torch 导入后强制：
  - `use_deterministic_algorithms(True)`（去掉 `warn_only`）、`cudnn.deterministic=True`、`benchmark=False`；
  - `allow_tf32=False`（matmul/cudnn）、`set_float32_matmul_precision("highest")`；
- 对 sklearn KMeans 做**全局工厂/类绑定**：`random_state=seed`、`n_init=1`、`algorithm="lloyd"`，`fit` 外包 `threadpoolctl.threadpool_limits(1)`；覆盖 `model.layers.KMeans` 与任意直接 `sklearn.cluster.KMeans` 调用；
- DataLoader：注入确定性的 `torch.Generator(seed+rank)` 与 `worker_init_fn`；若树自己传了 generator，保留并校验；
- 对树内 `set_seed` 的覆盖：bootstrap 必须在树的 `set_seed` 之后仍然强制严格 deterministic（可用函数级 patch 或 wrapper 二次锁定），不能出现“树把 `warn_only=True` 又打开”的情况。

### 3. MCP 集成
- **Stage2**：
  - MCP 服务器进程启动时（在自身 `import torch` 之前）设置 `CUBLAS_WORKSPACE_CONFIG`，并把确定性的 env 传给 Stage2 worker；
  - Stage2 worker 必须通过 fresh outer process（`run_det.py`/bootstrap 入口）启动目标树，**不得在已 import torch 的 worker 进程内 runpy**；
  - `stage2_start` 回包与 `stage2_status` 增加 `deterministic: true`、bootstrap 版本/哈希、env 快照哈希；
  - 若目标树的入口无法被 wrapper 覆盖（例如自定义 CUDA 初始化、非 Python 启动），`stage2_start` 必须 `refused: determinism unsupported` 或明确标记，不得静默降级。
- **Stage3**：
  - `stage3_start` 默认在子进程 env 设置 `GENREC_DETERMINISTIC=1`，harness 模板不得覆盖；
  - `stage3_status` 的 `launch` 块报告 `deterministic: true/false`、`FAST`/`compile` 状态；
  - 保留 `FAST=True` 的显式 opt-out（仅用于吞吐），并在 status/报告中记录。
- **默认策略**：MCP 启动默认确定性；`GENREC_ALLOW_NONDETERMINISTIC=1` 才允许旧路径，且必须在 status 中醒目标注。
- 更新 `.agent/skills/stage2-start-mcp/SKILL.md` 与 `stage3-start-mcp/SKILL.md`：确定性默认、status 字段、运行代价、改完需 `/mcp reconnect genrec`。

### 4. 验证矩阵（必须通过 MCP 工具启动，不手工 nohup）
- **Phase A（快速门）**：通过 MCP 对以下树各跑 2 次 10-epoch Stage2（同 seed）：
  - `TIGER_2018_base_rq`（纯 RQ）；
  - 至少两个机制树，建议 `graphm4_geokernel_v32_rq` 与 `graphffl_geokernel_v40_rq`（覆盖 graphcoord 目标 + v40 对称化）。
  - 要求：`first_batch`、init、epoch-loss 序列、SID 的 SHA256 逐位一致；Stage3 对同一 SID 跑 2 次短程/同协议，`test_final.json`/checkpoint 逐位一致。
- **Phase B（正式验证）**：通过 MCP 对至少一个机制树跑 3 次 1000-epoch Stage2 + 150-epoch Stage3，要求 SID/hits/checkpoint 逐位一致（span 0）或给出最小残余 span（目标 ≤10）及来源清单；Stage4 PASS、R2 归档。
- 对照 #975：base_rq 的 1,744 / R@10 0.0704 / span 0；对照 #973 的 span 367。
- 记录确定性模式的墙钟代价（Stage3 约 1.8×；Stage2 KMeans 单线程开销）。

### 5. 交付物
- `MCP_DETERMINISM_AUDIT.md`、`MCP_DETERMINISM_REPORT.md`（Phase A/B 矩阵、哈希、残余来源、代价）；
- bootstrap 代码 + 单测（env 在 import torch 前生效、KMeans 工厂、strict flags、DataLoader generator、树内 set_seed 覆盖）；
- MCP server 改动 + status 字段 + 技能文档；
- `model/*.py` 零 diff 的逐树 SHA-256 证据。

## 验收

1. 任意机制树经 `stage2_start`/`stage3_start` 默认进入确定性模式，status 可见；
2. Phase A：base_rq + 至少两个机制树的 Stage2 两次 10-epoch **SID/loss 逐位一致**；Stage3 两次一致；
3. Phase B：至少一个机制树的 3 次完整 Stage2/Stage3 **SID/hits 逐位一致（span 0）**，或 ≤10 且有完整残余清单；
4. 不可确定性化的树 fail-closed 或明确标注，不静默降级；
5. `model/*.py` 零 diff；不改机制、超参、协议、评估集；
6. 技能文档更新，`/mcp reconnect genrec` 后实测通过；
7. 运行代价记录完整。

## 边界

- 本 Issue 是基础设施集成，不是机制候选；允许为验证跑 2×10-epoch 和 3×完整基线，仅限确定性验证，不做多 seed/消融/候选重训；
- 不覆盖冻结树/已有结果；验证输出写 scratch 或独立目录；
- 若某棵树的随机源无法在不改 `model/*.py` 的前提下消除，记录为 inherent 并 fail-closed，不伪造逐位一致；
- 不改 Stage2/Stage3 的机制、超参、SID 准入、Stage3 冻结协议。

## 备注

- 这是 `#975`（校准树确定性）与 `#983`（reproduce 队列确定性）之后的最后一块：把同一套方法接到 **MCP 的通用启动路径**；
- 完成后，任何机制树的 Stage2/Stage3 都可以用 MCP 直接得到可复现的结论，后续候选比较不再受 run-to-run 方差干扰。
