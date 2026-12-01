## Stage3 结果与归档阻塞（issue #369）

### 结果（150 epochs、seed 42、beam 20、DDP4）

| 指标 | hop2diff | base_rq (R2 119) | beh_rq (R2 123) |
|---|---:|---:|---:|
| `test_R@10` | **0.079041** | 0.084491 | 0.103585 |
| `test_R@5` | 0.067496 | — | 0.082714 |
| final top-10 正确 L1 | 18,036 | 5,537 | 7,107 |
| `L2 \| L1` | 0.2928 | 0.4383 | 0.4293 |
| `L3 \| L2` | 0.3946 | 0.8826 | 0.8538 |
| full SID 命中 | 1,958 | 2,093 | 2,566 |

配对 user-cluster bootstrap（2,000 次）：相对 base **−0.005450**，95% CI `[−0.008397, −0.002663]`；
相对 beh **−0.024544**，95% CI `[−0.027773, −0.021355]`。

结论：机制按设计移动了 L1（L1 首次掉队从 17,665 降到 6,736），但首层码本塌缩到 40/256，
`L2|L1` 降到 0.293，瓶颈转移到 L2/L3，full R@10 下降。这是有效的负结果；按 §19g 不调参。

### 归档阻塞（INFRA_BLOCKED）

`decode_trace.py` 无法复现 **四卡 DDP** 生成的逐样本 rank：24,772 行中 724 个不一致
（rank0 0；rank1 254；rank2 243；rank3 227）。已尝试 canonical producer、合并回放 batch 1024、
每 rank 在各自 GPU 上回放，均相同。仓库内此前所有可归档 trace 的 Stage3 run 都是 world_size=1。

期间 HEAD 从 `6aa504544` 移到 `87987f298`（`eccba045f` 新增 in-test trace recorder）。新 recorder 仍
在 rank0 上回放全量测试集，并因 `SystemExit` 未被 `except Exception` 捕获而没有留下 warning/trace。

按 CLAUDE.md §6b，五件套缺 `decode_trace.npz` 不能上传；按 skill §6.1A，issue 保持 OPEN。
证据：`results/research/issue369/{INFRA_FAULTS.md,decode_trace.log,replay_check.log,replay_rank.log}`。

最小恢复选项（需 owner 授权）：

- **A (BUILD)**：授权修 `decode_trace.py`/in-test recorder，使其按 DDP rank 分片与原始推理状态回放；
- **B**：授权用同一 checkpoint 走单卡 `TEST_ONLY_CKPT` 评估，生成可回放的 generation（同时报告两种布局）；
- **C**：豁免本 DDP4 generation 的 trace 要求，归档其余四件并记录缺口。
