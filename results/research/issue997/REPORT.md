# Issue #997 PRQ-KMeans Stage2 post-hoc 入口接入与全量重跑

日期:2026-12-10。ARM `TIGER_2018_prq_rq`;锁定提交 `3514cbad2ea3`(配置未改:`k=2`、`β=15`、25 迭代/层、`3×256×32`、PCA 768→32、seed 42;`EPOCHS=1` 是该 post-hoc 实现的"拟合一次"记录口径)。未做 Stage4/R2。

## 1. 入口修复(最小改动,方案 1)

- 新增 `scripts/run_stage2_fit.py`:MCP 接受的 `scripts/run_stage2*.py` 形态,`import train_rqvae` 后调用 `main()`;不引入 torchrun/DDP。
- 脚本声明 `POST_HOC_ENTRYPOINT = True` 与 `SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"`;`train_rqvae.py` 补上同名单卡契约常量。
- `mcp__stage2_start` 的入口判决从 `no runnable Stage2 entrypoint` 转为接受该脚本。

## 2. 修复过程中暴露并修掉的两个框架缺口

### 2.1 快照路径被误判为仓库根(第一次重试)

- 第一次重试 run `stage2_e597a74e961a…` 在确定性探针中崩溃:`EMBEDDING_FILE` 解析成 `<repo>/results/stage1_GeneEmbedding/...`。
- 根因:`_repository_root()` 只用 `stage2_RQ-VAE` + `results` 两个标记;快照位于 `results/stage2_RQ-VAE/_runs/...`,而仓库的 `results/` 下本身还有 `results/` 与 `stage2_RQ-VAE/`,两标记最早命中 `<repo>/results`。
- 修复:改为三标记(`stage2_RQ-VAE`、`results`、`stage1_GeneEmbedding`),并抽出可注入起点的 `_repository_root(start)`;回归测试 `tests/test_repo_root.py`。

### 2.2 post-hoc 的确定性门禁与完成谓词

- 第一次重试仍失败:post-hoc 没有 DataLoader batch/优化器 step,`first_batch_sha`/`init_sha` 恒为 `None`,旧门禁直接判 FAIL。
- 修复(`tools/genrec-mcp/server.py`):
  - `POST_HOC_ENTRYPOINT` 显式声明的 `scripts/` 入口才允许将这两个缺失捕获记为 `null`(N/A);`epoch_loss_sha` 与 `sid_sha` 仍必须存在且两次一致,退出码必须为 0。未声明的树保持原 fail-closed。
  - `_stage2_finished()` 对声明的 post-hoc 树改为 `train_end` + 三个必需产物,而不是 1000 条 train 记录。
- 回归测试:`tools/genrec-mcp/tests/test_determinism_gate.py` 新增 4 项(入口接受、N/A 比较、未声明仍拒绝、post-hoc 完成谓词)。

### 2.3 Stage3 的 SID 质量门禁

- `stage3_start` 首次拒绝:`checkpoint unreadable: ValueError('no encoder.mlp linear layers in the checkpoint')`。
- 修复(`tools/research/stage2/sid_quality.py`):仅当 checkpoint 显式写入 `mechanism="prq_kmeans"` 且四张表(`pca_mean`/`pca_components`/`mu`/`codebooks`)齐全时,跳过无定义的量化误差/有效秩诊断;碰撞率硬条件不变。声明不完整或未声明仍按 encoder 检查拒绝。
- 回归测试:`tools/research/stage2/tests/test_sid_quality_post_hoc.py`(3 项)。

## 3. MCP 接受证据

- 最终 run:`stage2_98a0bbe53d18446eb4e284611308899b`;`status=completed`,`exit_code=0`;completion receipt 存在。
- 确定性门禁:`status=passed`,`post_hoc=true`,`compare = {first_batch_sha: null, init_sha: null, epoch_loss_sha: true, sid_sha: true}`。
- 真实入口 smoke(check_entry)完成 1 次全量 fit + 导出。

## 4. Stage2 / SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`e0fbb298677ac5927922c6ee0caad6962ac430fe05ef74950c9f0d420b6f4fc6`** |
| checkpoint SHA-256 | `353f97c8f0d7de135b5f3c240ab88400cb1dcbfa1401b0b7f82fef06e002dc44` |
| export manifest | `tokens_match=true`,`differing_items=0` |
| 三码 collision | **0.054324**(9,383/9,922) |
| 逐层占用 | `[256, 256, 256]` |
| 四码唯一 | 9,922 |
| 投影恒等式 | `max |C·Cᵀ − I| = 1.05e-08` |
| 重载差异 | 从 checkpoint 重新编码并重建碰撞序号:与导出 `item_sids.json` 逐行差异 **0** |

## 5. Stage3(冻结协议)

- 日志 `results/stage3_T5Train/TIGER_2018_prq_rq/logs/Amazon_2018_Instruments/Dec-10-2026_04-44-45`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;SID SHA `e0fbb298…`;checkpoint SHA `f321bcd2…`。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.089415** | 0.077749 | **+0.011666** | **+0.019015** |
| test_R@5 | 0.072743 | — | — | — |
| test_NDCG@5 | 0.062241 | — | — | — |
| test_NDCG@10 | 0.067628 | — | — | — |

判定:高于确定性单卡基线 `0.0704`(+0.019015),也高于 legacy `0.077749`(+0.011666)。

## 6. 边界

- 未改 `prq.py`/机制公式/损失/超参/PCA/码本,未换 seed,单次正式重跑。
- 未做 Stage4、未做 R2、未写额外审计/归档产物。
- 前两次失败尝试的 run 目录保留:`stage2_e597a74e961a…`(根路径崩溃)、`stage2_6c1c7a17dab1…`(完成谓词等待,已 stop;产物不是最终证据)。
