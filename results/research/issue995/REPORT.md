# Issue #995 GrIS / RQ-GAE 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_grisrq_rq`;锁定提交 `4926ac1fc545`;config `7007c1885ab3…`。只跑 Stage2 + Stage3,未做 Stage4/R2。

## 门禁第一次拒绝(未绕过)

- 首次启动 run_id `stage2_1a60fbb59b6147a47c8a7b396266344f948` 的变体为 `stage2_1a60fbb59b6147c8a7b396266344f948`。
- `mcp__stage2_start` 走完真实入口 smoke 后,`determinism gate failed`,`status=refused`,worker 退出;未进入 1000 epoch。
- 门禁两次 10-epoch 探针(`results/research/issue988/gate/stage2_1a60fbb59b6147c8a7b396266344f948/run{1,2}/run.json`)四个哈希全部不同:

| key | run1 | run2 |
|---|---|---|
| first_batch_sha | `e94a28c4b827…` | `45b9d525e879…` |
| init_sha | `fab22e7db804…` | `349516809a4e…` |
| epoch_loss_sha | `d546ab358c3f…` | `a98bf24d12b1…` |
| sid_sha | `08569dca5c3a…` | `a12f2f5d7f82…` |

## 根因(定位到算子,不是随机种子)

- 数据管线逐项对比:embedding (`07f97a3ed6e3…`)、邻接索引/权重、`torch.randperm` 首置换 (`a8977ffd7231…`) 两次运行完全一致。
- 唯一不一致的是离线 APPNP 的 `fused` 输出:GPU 两次 `07decd34b783…` vs `ae71b229e987…`;CPU 两次均为 `e11a34597b8c…`。
- 结论:CUDA 稀疏 SpMM 的累加顺序非确定性,导致首个 batch 内容不同,进而 KMeans 初始化、epoch loss 与 SID 全部漂移。

## 最小确定性修复(不改机制数学)

- `train_rqvae.py` 抽出 `build_fused_input()`,把离线 APPNP 固定到 CPU 执行(邻接构建、10 步 APPNP、标准化公式不变,仅执行设备由 cuda 改为 cpu;fused 原本就立即 `.cpu()`)。
- 新增回归测试 `tests/test_apnp_determinism.py`:两个全新解释器进程各算一次 `build_fused_input`,要求 fused 字节哈希相同。修复前失败(两份哈希不同),修复后通过。
- 既有机制测试 `tests/test_gris.py` 9 项全部通过。

## 重试(修复后一次)

- run_id `stage2_314db03dc25a4208ad71567dac55abc2`;确定性门禁通过,进入正式 1000 epoch。
- Stage2 完成:trainer collision **0.022375**,raw unique 9,700/9,922。
- 导出 `item_sids.json` SHA-256 **`a9211a3147bbfc6cf74f9a5571bd9107f94ac8dcda69835f53643e7ea685a73d`**;export manifest `tokens_match=true`。
- 最终三码 collision **0.022375**(9,700/9,922);占用 `[256,256,256]`;四码唯一 9,922。
- Stage3:单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;日志 `Dec-10-2026_03-53-34`;checkpoint SHA-256 `11edab812e52…`;`n_eval=24,772`;SID SHA `a9211a31…`。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.080292** | 0.076457 | **+0.003835** | **+0.009892** |
| test_R@5 | 0.068303 | — | — | — |
| test_NDCG@5 | 0.060721 | — | — | — |
| test_NDCG@10 | 0.064595 | — | — | — |

判定:高于确定性单卡基线 `0.0704`(+0.009892),也高于 legacy `0.076457`(+0.003835)。

## 口径说明与边界

- 本次 Stage2 的 APPNP 在 CPU 上求值;与历史 GPU 稀疏 SpMM 相比只有浮点累加顺序差异,机制公式(APPNP、图重建损失、RQ 核心)未改。
- 未做 Stage4、未做 R2、未写额外审计/归档产物;未调参、未换 seed;单次重跑,旧值保留为 legacy。
