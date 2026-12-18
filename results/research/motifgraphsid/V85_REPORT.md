# MotifGraphSID v85 诊断：top strict-clean 候选树的聚焦边界测试执行审计

状态：**diagnostic-only；未启动正式 Stage2/Stage3 训练；未读取 `train/valid/test.parquet` 标签；未运行全量 benchmark。**
轮次：89/100（双曲限定 next-item ranking 的新 prompt）。
输出：

- 脚本：`results/research/motifgraphsid/audit_v85_boundary_test_execution.py`
- JSON：`results/research/motifgraphsid/V85_BOUNDARY_TEST_AUDIT.json`
  - sha256：`078e02aeb2d911185a9d5c08e07f5b8037539273649bb822311f9f5d0b548d0c`
- 本报告：`results/research/motifgraphsid/V85_REPORT.md`

---

## 1. 上一轮复核与起始状态

- 起始 HEAD：`aed9622a4be987c22020ddeaa325257eca9a2583`，工作区干净。
- 起始 `.omp/motifgraphsid-loop-state.json`：`iteration=89`、`maxIterations=100`、`status=continue`、`pendingContinuation=false`。
- 上轮 v84 全量源码边界审计结论：43 个原 `ranking_only` 臂的 framework/snapshot 边界全部 clean（framework_violations `0`、snapshot_issues `0`），但 5 个旧臂（v7/v12/v13/v14/v17）在活跃 target export 路径执行切线 canonicalization 后处理，已撤销为 out-of-scope target post-processing；`V80_SCOPE_CORRECTION.json` 更正为 `ranking_only=38`、`target_transform_hyperbolic=7`。
- 本轮对 top strict-clean in-scope 候选树 v38/v40/v41/v44/v48/v70 及 v3 基线的选定边界测试做实际执行验证。

---

## 2. Stage4 MCP 诊断结果

本轮实际调用：

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v41_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

- 退出码：`0`
- Bundle：`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v41_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`
- SHA-256：`abd88d1e263fad74abbb4f343869ed90b50f67944232e6fa189852be2b29fc5d`

| validation paired (v41 vs v3) | v41 hits | v3 hits | delta_pp | McNemar p | bootstrap CI95 | discordant |
|---|---:|---:|---:|---:|---|---|
| top-10 | 1485 | 806 | **+2.7452** | `2.019e-121` | `[2.5026, 2.9636]` | 806/127 |
| top-5 | 1337 | 612 | **+2.9312** | `9.354e-164` | `[2.6967, 3.1697]` | 782/57 |
| top-1 | 513 | 270 | **+0.9825** | `5.146e-27` | `[0.8086, 1.1564]` | 384/141 |

SID layers / target geometry：
- L1 `138 vs 46` collision `.986092 vs .995364`；L2 `6569 vs 4276` `.337936 vs .569039`；L3 `9590 vs 9482` `.033461 vs .044346`；
- migration same_fraction：L1 `.004838`，L2/L3/full `0`；
- target overlap@10 `.4694`，valid mask agreement `1.0`；effrank `24.600 vs 25.313`，mean pair cos `.036604 vs .114722`。

---

## 3. 聚焦边界测试执行结果（7/7 trees, all passed）

运行方式：在 `genrec_env_v2` Python 3.9 下，逐候选树 cwd 运行选定测试：
`python3.9 -m pytest -q -p no:cacheprovider <selectors>`；环境设置 `PYTHONDONTWRITEBYTECODE=1`、`CUDA_VISIBLE_DEVICES=""`；每树只跑列出的边界测试，不跑全量 suite/训练。

### 3.1 每树结果

| version | selected tests | passed | failed | errors | skipped | returncode | wall_time_s |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 (ref) | 5 | 5 | 0 | 0 | 0 | 0 | 10.925 |
| v38 | 7 | 7 | 0 | 0 | 0 | 0 | 6.462 |
| v40 | 8 | 8 | 0 | 0 | 0 | 0 | 4.728 |
| v41 | 7 | 7 | 0 | 0 | 0 | 0 | 4.403 |
| v44 | 7 | 7 | 0 | 0 | 0 | 0 | 4.495 |
| v48 | 7 | 7 | 0 | 0 | 0 | 0 | 4.980 |
| v70 | 7 | 7 | 0 | 0 | 0 | 0 | 4.609 |

合计：selected `48`，passed `48`，failed `0`，errors `0`，skipped `0`；`passed_trees = ['v3','v38_hyperbolic','v40_hyperbolic','v41_hyperbolic','v44_hyperbolic','v48_hyperbolic','v70_hyperbolic']`，`failed_trees = []`，`all_passed = true`。

### 3.2 测试覆盖内容

共同 readout/STE/Huber/disabled 测试（所有 7 树均运行）：

- `tests/test_motifgraphsid_grad.py::test_structure_distillation_loss_reaches_readout_and_encoder`
- `tests/test_motifgraphsid_grad.py::test_cumulative_quantized_forward_value_and_ste_backward`
- `tests/test_motifgraphsid_grad.py::test_structure_loss_is_disabled_with_zero_weight_and_empty_mask`
- `tests/test_motifgraphsid_grad.py::test_huber_formula_matches_reference`

共同 wiring switch 测试（所有 7 树均运行）：

- `tests/test_trainer_wiring.py::test_fixed_structure_weight_and_switch_gate`

候选树共同 stop-gradient prototype detach/backprop 测试（6 个候选树）：

- `tests/test_motifgraphsid_grad.py::test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor`

各候选树 mechanism-specific detach/boundary 测试：

- v38：`test_reverse_consensus_consistency_detaches_views_and_table_and_trains_fused_anchor_rows`
- v40：上述 reverse consensus detach 测试 + `test_logit_mean_reverse_consensus_uses_mean_view_logits_teacher`
- v41：`test_attention_weighted_reverse_consensus_detaches_views_attention_and_table`
- v44：`test_attention_weighted_view_consensus_prototypes_and_stop_gradient_logits`
- v48：`test_symmetric_entropy_radial_prototype_hyperbolic_logits_uses_anchor_and_prototype_radii_and_detaches`
- v70：`test_hyperbolic_reverse_consensus_loss_formula_masking_and_detachment`

v3 参照树无 hyperbolic 机制，仅运行 4 个共同 readout/STE/Huber/disabled 测试 + wiring switch 测试（5 passed）。

---

## 4. 双曲假设与机制规格

本轮执行测试验证了 V83 静态源码边界审计的实际行为前提：

- 允许的双曲几何仅在 motif-fusion next-item ranking：
  $$s_{ij}=-d_{\mathbb H,c=1}(z_i^{fused},\operatorname{detach}(z_j^{prototype})),\quad
  d_{\mathbb H,c=1}(u,v)=2\operatorname{asinh}\sqrt{\sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)+\frac12\sinh\|u\|\sinh\|v\|(1-\cos\angle(u,v))+\varepsilon^2},\ \varepsilon=10^{-6}.$$
- RQ-VAE 侧保持 v3 原始边界：
  $$\mathcal L_{struct}=0.05\,\operatorname{Huber}_{\delta=1}(\operatorname{head}(q),t),\quad q=q_1+q_2+q_3;$$
  raw fused unit target；Euclidean squared quantization；L1/L2 argmin、L3 Sinkhorn (`epsilon=0.003`, `iters=50`, `center_distance`) 不变。
- 禁止双曲 readout/residual loss、双曲 quantization cost、exp/log/tangent/canonicalize target 后处理、以及双曲几何直接改写 SID collision/entropy 目标。

本轮未新建候选、未启动正式训练。既有 Stage2/Stage3 参考结果保持：
- **v41**：R@10 `0.106168`、R@5 `0.084733`、NDCG@10 `0.077928`、full hits `2630`；
- v3：R@10 `0.1041095`、R@5 `0.0836428`、NDCG@10 `0.0759519`、full hits `2579`；
- v38：R@10 `0.104796`、NDCG@10 `0.078136`（历史最佳 NDCG@10）；
- `base_rq` R@10 `0.094663`；`beh_rq` R@10 `0.103585`；
- out-of-scope 对照：v54 `0.105482`、v72 `0.101001`、v75 `0.100840`（export rewrite invalid）。

---

## 5. 测试与执行结果

- v85 聚焦边界测试脚本实际执行成功：`exit 0`（总耗时约 41.8s；7/7 trees，全部 selected tests passed）。
- 必须的 Stage4 MCP `stage4_collect` v41 vs v3 调用成功：`exit 0`，bundle sha256 `abd88d1e263fad74abbb4f343869ed90b50f67944232e6fa189852be2b29fc5d`。
- 未启动正式 Stage2/Stage3 训练；未读取 parquet 标签；未跑全量 benchmark；未修改候选树源码。
- 提交前运行 `python3 tools/commit_guard.py`；最终 commit 与推送 gate 结果见当轮最终汇报。

---

## 6. 状态与下一步

- 起始 HEAD：`aed9622a4be987c22020ddeaa325257eca9a2583`；本轮新增脚本、V85 JSON、报告。
- `.omp/motifgraphsid-loop-state.json` 将写入：`enabled=true`、`iteration=89`、`maxIterations=100`、`status="continue"`、`pendingContinuation=false`、`lastCommit`/`lastResultCommit` 本轮 SHA、`lastResult` v85 边界测试执行摘要、`decision`（7/7 trees 48/48 boundary tests passed；V83 静态边界覆盖得到运行时验证；v41 仍 strict-clean 最佳）。
- `nextHypothesis`（第 90 轮）：**v86 diagnostic** — 对下一批 strict-clean ranking-only 候选树（v29/v30/v39/v42/v43/v45）执行同样的聚焦边界测试执行审计（共同 readout/STE/Huber/disabled/wiring + stop-gradient/detach/mechanism-specific 边界测试；不跑全量 suite/benchmark，不启动训练），扩展 runtime 验证覆盖不同 ranking-only 机制家族；调用 Stage4 MCP，输出 V86 JSON/report；保持 `status="continue"` 直到第 100 轮。
