# MotifGraphSID v86 诊断：下一批 strict-clean 候选树的聚焦边界测试执行审计

状态：**diagnostic-only；未启动正式 Stage2/Stage3 训练；未读取 `train/valid/test.parquet` 标签；未运行全量 benchmark。**
轮次：90/100（双曲限定 next-item ranking 的新 prompt）。
输出：

- 脚本：`results/research/motifgraphsid/audit_v86_boundary_test_execution.py`
- JSON：`results/research/motifgraphsid/V86_BOUNDARY_TEST_AUDIT.json`
  - sha256：`59fa5862b7947e3281d9832b2c97260edade1bfcd2f634863b6f9a014a399b5c`
- 本报告：`results/research/motifgraphsid/V86_REPORT.md`

---

## 1. 上一轮复核与起始状态

- 起始 HEAD：`e2ed7be0e0f2cab89e392f9d5f410b718b94884f`，工作区干净。
- 起始 `.omp/motifgraphsid-loop-state.json`：`iteration=90`、`maxIterations=100`、`status=continue`、`pendingContinuation=false`。
- 上轮 v85 结果：v3 + top in-scope v38/v40/v41/v44/v48/v70 共 7 树，48/48 selected boundary tests passed，0 failed/errors；V83 静态边界覆盖已得到运行时验证。
- 本轮对下一批 strict-clean in-scope ranking-only 臂 v29/v30/v39/v42/v43/v45 做同样的聚焦边界测试执行审计。

---

## 2. Stage4 MCP 诊断结果

本轮实际调用：

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v29_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

- 退出码：`0`
- Bundle：`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v29_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/77805c5d7136_5ac79efa7647/collect.json`
- SHA-256：`4e53d45e9f3f74cd673aa5f795328c0f75b4c671a2a0812956649b352a72c06e`

| validation paired (v29 vs v3) | v29 hits | v3 hits | delta_pp | McNemar p | bootstrap CI95 | discordant |
|---|---:|---:|---:|---:|---|---|
| top-10 | 1525 | 806 | **+2.9069** | `3.989e-113` | `[2.6563, 3.1415]` | 864/145 |
| top-5 | 1344 | 612 | **+2.9595** | `2.374e-152` | `[2.7290, 3.2102]` | 814/82 |
| top-1 | 510 | 270 | **+0.9703** | `3.259e-26` | `[0.8045, 1.1482]` | 384/144 |

SID layers / target geometry：
- v29 candidate global：L1 distinct `64` / collision `.993550`；L2 `5076` / `.488410`；L3 `9443` / `.048277`；full `9922` / `0`；
- migration same_fraction：L1 `.042330`，L2 `.000504`，L3 `0`，full `0`；
- target overlap@10 `0.4203`，valid mask agreement `1.0`；
- v29 effrank `17.9370` vs v3 `25.3130`；mean pair cos `.130763` vs `.114722`；
- v29 Stage3 R@10 `.103544` 仍低于 v41 `.106168`（validation top10 高于 v41 的 1485，再次显示 target validation top10 不直接仲裁 Stage3）。

---

## 3. v86 聚焦边界测试执行结果（6/6 trees, 48/48 passed）

运行方式：`genrec_env_v2` Python 3.9 下逐候选树 cwd 运行：
`python3.9 -m pytest -q -p no:cacheprovider <selectors>`；环境 `PYTHONDONTWRITEBYTECODE=1`、`CUDA_VISIBLE_DEVICES=""`；仅跑选定边界测试，不跑全量 suite/训练。

| version | selected | passed | failed | errors | skipped | rc | wall_time_s |
|---|---:|---:|---:|---:|---:|---:|---:|
| v29 | 8 | 8 | 0 | 0 | 0 | 0 | 51.373 |
| v30 | 8 | 8 | 0 | 0 | 0 | 0 | 7.850 |
| v39 | 8 | 8 | 0 | 0 | 0 | 0 | 6.561 |
| v42 | 8 | 8 | 0 | 0 | 0 | 0 | 4.476 |
| v43 | 8 | 8 | 0 | 0 | 0 | 0 | 4.685 |
| v45 | 8 | 8 | 0 | 0 | 0 | 0 | 4.102 |

合计：selected `48`，passed `48`，failed `0`，errors `0`，skipped `0`；`passed_trees` 包含全部 6 树，`failed_trees=[]`，`all_passed=true`；脚本总耗时约 `79.8s`（v29 包含首次 torch/scipy import 初始化开销）。

### 3.1 共同测试（每个候选树均运行）

- `tests/test_motifgraphsid_grad.py::test_structure_distillation_loss_reaches_readout_and_encoder`
- `tests/test_motifgraphsid_grad.py::test_cumulative_quantized_forward_value_and_ste_backward`
- `tests/test_motifgraphsid_grad.py::test_structure_loss_is_disabled_with_zero_weight_and_empty_mask`
- `tests/test_motifgraphsid_grad.py::test_huber_formula_matches_reference`
- `tests/test_trainer_wiring.py::test_fixed_structure_weight_and_switch_gate`
- `tests/test_motifgraphsid_grad.py::test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor`

### 3.2 各树 mechanism-specific tests

- v29：`test_v3_faithful_euclidean_logits_and_dual_loss_terms`、`test_v3_faithful_dual_geometry_training_reduces_loss`
- v30：`test_radial_prototype_hyperbolic_logits_detaches_table_prototypes`、`test_radial_prototype_dual_geometry_training_reduces_loss`
- v39：`test_reverse_consensus_hyperbolic_consistency_detaches_views_and_trains_fused_anchor_rows`、`test_dual_reverse_consensus_consistency_dual_geometry_training_reduces_loss`
- v42：`test_dual_consensus_reverse_consensus_detaches_views_attention_and_table`、`test_dual_consensus_reverse_consensus_uses_fixed_equal_uniform_attention_mixture`
- v43：`test_attention_weighted_logit_consensus_detaches_views_attention_and_table`、`test_attention_weighted_logit_consensus_uses_weighted_mean_logits_teacher`
- v45：`test_dense_dual_row_reverse_consensus_averages_anchors_and_targets_and_grad_rows`、`test_attention_weighted_reverse_consensus_detaches_views_attention_and_table`

结论：V83 静态边界覆盖的机制家族（dual-geometry v29、radial-prototype v30、dual reverse-consensus v39、equal dual-consensus v42、logit-consensus v43、dense dual-row v45）在当前环境全部实际测试通过，无失败/回归。

---

## 4. 双曲假设与机制规格

本轮只做聚焦测试执行审计，未修改候选树/训练配置、未新建候选、未启动正式训练。边界保持：

- 双曲几何仅进入 motif-fusion next-item ranking：
  $$s_{ij}=-d_{\mathbb H,c=1}(z_i^{fused},\operatorname{detach}(z_j^{prototype})),\quad
  d_{\mathbb H,c=1}(u,v)=2\operatorname{asinh}\sqrt{\sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)+\frac12\sinh\|u\|\sinh\|v\|(1-\cos\angle(u,v))+\varepsilon^2},\ \varepsilon=10^{-6}.$$
- RQ-VAE 侧保持 v3：
  $$\mathcal L_{struct}=0.05\,\operatorname{Huber}_{\delta=1}(\operatorname{head}(q),t),\quad q=q_1+q_2+q_3;$$
  raw fused unit target；Euclidean squared quantization；L1/L2 argmin、L3 Sinkhorn (`epsilon=0.003`, `iters=50`, `center_distance`) 不变。
- 禁止双曲 readout/residual loss、双曲 quantization cost、exp/log/tangent/canonicalize target 后处理、双曲直接改写 SID collision/entropy 目标。

Stage2/Stage3 参考结果（无新增正式训练）：
- **v41**：R@10 `0.106168`、R@5 `0.084733`、NDCG@10 `0.077928`、full hits `2630`；
- v3：R@10 `0.1041095`、R@5 `0.0836428`、NDCG@10 `0.0759519`、full hits `2579`；
- v38：R@10 `0.104796`、NDCG@10 `0.078136`；
- `base_rq` R@10 `0.094663`；`beh_rq` R@10 `0.103585`；
- out-of-scope 对照：v54 `0.105482`、v72 `0.101001`、v75 `0.100840`（export rewrite invalid）。

---

## 5. 测试与执行结果

- v86 边界测试脚本实际执行成功：`exit 0`（约 79.8s；6/6 trees，48/48 selected tests passed）。
- 必须的 Stage4 MCP `stage4_collect` v29 vs v3 调用成功：`exit 0`，bundle sha256 `4e53d45e9f3f74cd673aa5f795328c0f75b4c671a2a0812956649b352a72c06e`。
- 未启动正式 Stage2/Stage3 训练；未读取 parquet 标签；未跑全量 benchmark；未修改候选树源码。
- 提交前运行 `python3 tools/commit_guard.py`；最终 commit 与推送 gate 结果见当轮最终汇报。

---

## 6. 状态与下一步

- 起始 HEAD：`e2ed7be0e0f2cab89e392f9d5f410b718b94884f`；本轮新增脚本、V86 JSON、报告。
- `.omp/motifgraphsid-loop-state.json` 将写入：`enabled=true`、`iteration=90`、`maxIterations=100`、`status="continue"`、`pendingContinuation=false`、`lastCommit`/`lastResultCommit` 本轮 SHA、`lastResult` v86 下一批边界测试执行摘要、`decision`（6/6 trees 48/48 passed；多 ranking-only 机制家族 runtime 边界验证通过；v41 仍 strict-clean 最佳）。
- `nextHypothesis`（第 91 轮）：**v87 diagnostic** — 对下一批 strict-clean 旧机制候选树 v21/v22/v23/v24/v25/v26/v27/v28 执行聚焦边界测试执行审计；对缺少通用 stop-gradient prototype 测试的早期臂按其实际存在的边界测试（readout/STE/Huber/disabled/wiring + mechanism-specific）执行并记录覆盖差异；不跑全量 suite/benchmark，不启动训练；调用 Stage4 MCP，输出 V87 JSON/report；保持 `status="continue"` 直到第 100 轮。
