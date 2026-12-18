# MotifGraphSID v88 诊断：v6–v20 剩余旧机制树的聚焦边界测试执行审计

状态：**diagnostic-only；未启动正式 Stage2/Stage3 训练；未读取 `train/valid/test.parquet` 标签；未运行全量 benchmark。**
轮次：92/100（双曲限定 next-item ranking 的新 prompt）。
输出：

- 脚本：`results/research/motifgraphsid/audit_v88_boundary_test_execution.py`
- JSON：`results/research/motifgraphsid/V88_BOUNDARY_TEST_AUDIT.json`
  - sha256：`f022cbc6a4bdea3df47452bf84fb6077a8cfe83ec9a38cfd4fea10853952ed16`
- 本报告：`results/research/motifgraphsid/V88_REPORT.md`

---

## 1. 上一轮复核与起始状态

- 起始 HEAD：`63e61412fdc30db665a4abe48625460e5ce0b51a`，工作区干净。
- 起始 `.omp/motifgraphsid-loop-state.json`：`iteration=92`、`maxIterations=100`、`status=continue`、`pendingContinuation=false`。
- 上轮 v87 结果：strict-clean arms v21–v28 共 8 树，59/59 selected boundary tests passed，0 failed/errors；v21–v24 缺 stop-gradient prototype 测试的 legacy 覆盖差异已记录。
- 本轮对剩余旧机制 strict-clean 树 v6/v8/v9/v10/v11/v15/v16/v18/v19/v20 做聚焦边界测试执行审计。

---

## 2. Stage4 MCP 诊断结果

本轮实际调用：

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v8_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

- 退出码：`0`
- Bundle：`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v8_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/f3583643f8cf_5ac79efa7647/collect.json`
- SHA-256：`f4beea707f5359e13e03d6c5da2af1251397ecce37cfcd3608c430eee7d993e4`

| validation paired (v8 vs v3) | v8 hits | v3 hits | delta_pp | McNemar p | bootstrap CI95 | discordant |
|---|---:|---:|---:|---:|---|---|
| top-10 | 761 | 806 | **-0.1819** | `0.1892` | `[-0.4407, 0.0850]` | 539/584 |
| top-5 | 394 | 612 | **-0.8814** | `1.715e-12` | `[-1.1200, -0.6347]` | 368/586 |
| top-1 | 70 | 270 | **-0.8086** | `7.679e-29` | `[-0.9462, -0.6671]` | 70/270 |

SID layers / target geometry：
- v8 candidate global：L1 distinct `50` / collision `.994961` / max_bucket `2641`；L2 `3612` / `.635960`；L3 `8861` / `.106934`；full `9922` / `0`；
- migration same_fraction：L1 `.006148`，L2/L3/full `0`；
- target overlap@10 `0.009736`，valid mask agreement `1.0`；
- v8 target effrank `2.0724` vs v3 `25.3130`；norm mean `5.00996`（min `.57599` / max `8.30542`）；mean pair cos `.007357` vs `.114722`；
- v8 Stage3 R@10 `.091272` 远低于 v41 `.106168`，与其极低 effrank / 大径向扩散一致（v79 分支关闭证据）。

---

## 3. v88 聚焦边界测试执行结果（10/10 trees, 70/70 passed）

运行方式：`genrec_env_v2` Python 3.9 下逐候选树 cwd 运行 `python3.9 -m pytest -q -p no:cacheprovider <selectors>`；环境 `PYTHONDONTWRITEBYTECODE=1`、`CUDA_VISIBLE_DEVICES=""`；仅跑选定边界测试，不跑全量 suite/训练。

| version | selected | passed | failed | errors | skipped | rc | wall_time_s | legacy_no_stopgrad_test |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v6 | 7 | 7 | 0 | 0 | 0 | 0 | 6.660 | true |
| v8 | 7 | 7 | 0 | 0 | 0 | 0 | 6.258 | true |
| v9 | 7 | 7 | 0 | 0 | 0 | 0 | 5.926 | true |
| v10 | 7 | 7 | 0 | 0 | 0 | 0 | 5.939 | true |
| v11 | 7 | 7 | 0 | 0 | 0 | 0 | 5.650 | true |
| v15 | 7 | 7 | 0 | 0 | 0 | 0 | 5.819 | true |
| v16 | 7 | 7 | 0 | 0 | 0 | 0 | 6.935 | true |
| v18 | 7 | 7 | 0 | 0 | 0 | 0 | 6.706 | true |
| v19 | 7 | 7 | 0 | 0 | 0 | 0 | 7.324 | true |
| v20 | 7 | 7 | 0 | 0 | 0 | 0 | 6.028 | true |

合计：selected `70`，passed `70`，failed `0`，errors `0`，skipped `0`；`passed_trees` 包含全部 10 树，`failed_trees=[]`，`all_passed=true`；各树 wall time 合计约 `63.25s`，脚本总耗时约 `64.3s`。

### 3.1 共同测试（所有 10 树）

- `tests/test_motifgraphsid_grad.py::test_structure_distillation_loss_reaches_readout_and_encoder`
- `tests/test_motifgraphsid_grad.py::test_cumulative_quantized_forward_value_and_ste_backward`
- `tests/test_motifgraphsid_grad.py::test_structure_loss_is_disabled_with_zero_weight_and_empty_mask`
- `tests/test_motifgraphsid_grad.py::test_huber_formula_matches_reference`
- `tests/test_trainer_wiring.py::test_fixed_structure_weight_and_switch_gate`

**覆盖差异**：v6–v20 全部属于 V84 记录的 19 个早于 stop-gradient prototype 机制的旧臂，测试文件中不定义 `test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor`；本轮明确记录 `legacy_no_stopgrad_test=true`，不伪造或跳过缺失名称。

### 3.2 各树 mechanism-specific tests

- v6：`test_hyperbolic_ranking_logits_mask_anchor_self_and_backprop_to_residual`、`test_hyperbolic_residual_ranking_reduces_loss_and_reports_geometry`
- v8：`test_hyperbolic_query_candidate_logits_backprop_to_candidates_and_scale`、`test_hyperbolic_query_candidate_ranking_reduces_loss_and_exports_tangent_coords`
- v9：`test_hyperbolic_shell_logits_unit_radius_normalization_and_scale_invariance`、`test_hyperbolic_shell_ranking_reduces_loss_and_exports_unit_tangent_coords`
- v10：`test_hyperbolic_joint_fusion_logits_backprop_to_fusion_and_candidates`、`test_hyperbolic_joint_fusion_training_reduces_loss_and_exports_coords`
- v11：`test_radial_hyperbolic_logits_mask_self_and_backprop_to_log_radius`、`test_radial_hyperbolic_ranking_reduces_loss_and_exports_coords`
- v15：`test_disentangled_hyperbolic_logits_mask_self_and_backprop_to_residual_and_radius`、`test_disentangled_hyperbolic_ranking_reduces_loss_and_exports_coords`
- v16：`test_additive_disentangled_hyperbolic_logits_preserves_additive_vectors_and_gradients`、`test_additive_disentangled_ranking_reduces_loss_and_exports_coords`
- v18：`test_radial_base_additive_hyperbolic_logits_scales_base_only_and_backprops`、`test_radial_base_additive_ranking_reduces_loss_and_exports_coords`
- v19：`test_radial_base_additive_hyperbolic_logits_scales_base_only_and_backprops`、`test_decoupled_export_uses_additive_residual_while_preserving_radial_teacher`
- v20：`test_radial_base_additive_hyperbolic_logits_scales_base_only_and_backprops`、`test_radial_base_additive_ranking_reduces_loss_and_exports_coords`

结论：v6–v20 旧机制家族的边界测试在当前环境全部通过；无失败/回归。

---

## 4. 双曲假设与机制规格

本轮只做聚焦测试执行审计，未修改候选树/训练配置、未新建候选、未启动正式训练。边界保持：

- 双曲几何仅进入 motif-fusion next-item ranking：
  $$s_{ij}=-d_{\mathbb H,c=1}(z_i^{fused},\operatorname{detach}(z_j^{prototype})),\quad
  d_{\mathbb H,c=1}(u,v)=2\operatorname{asinh}\sqrt{\sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)+\frac12\sinh\|u\|\sinh\|v\|(1-\cos\angle(u,v))+\varepsilon^2},\ \varepsilon=10^{-6}.$$
- RQ-VAE 侧保持 v3：
  $$\mathcal L_{struct}=0.05\,\operatorname{Huber}_{\delta=1}(\operatorname{head}(q),t),\quad q=q_1+q_2+q_3;$$
  raw fused unit target；Euclidean squared quantization；L1/L2 argmin、L3 Sinkhorn (`epsilon=0.003`, `iters=50`, `center_distance`) 不变；
- 禁止双曲 readout/residual、双曲 quantization cost、exp/log/tangent/canonicalize target 后处理、双曲直接改写 SID collision/entropy 目标。

Stage2/Stage3 参考结果（无新增正式训练）：
- **v41**：R@10 `0.106168`、R@5 `0.084733`、NDCG@10 `0.077928`、full hits `2630`；
- v3：R@10 `0.1041095`、R@5 `0.0836428`、NDCG@10 `0.0759519`、full hits `2579`；
- v38：R@10 `0.104796`、NDCG@10 `0.078136`；
- `base_rq` R@10 `0.094663`；`beh_rq` R@10 `0.103585`；
- out-of-scope 对照：v54 `0.105482`、v72 `0.101001`、v75 `0.100840`（export rewrite invalid）。

---

## 5. 测试与执行结果

- v88 边界测试脚本实际执行成功：`exit 0`（约 64.3s；10/10 trees，70/70 selected tests passed）。
- 必须的 Stage4 MCP `stage4_collect` v8 vs v3 调用成功：`exit 0`，bundle sha256 `f4beea707f5359e13e03d6c5da2af1251397ecce37cfcd3608c430eee7d993e4`。
- 未启动正式 Stage2/Stage3 训练；未读取 parquet 标签；未跑全量 benchmark；未修改候选树源码。
- 提交前运行 `python3 tools/commit_guard.py`；最终 commit 与推送 gate 结果见当轮最终汇报。

---

## 6. 状态与下一步

- 起始 HEAD：`63e61412fdc30db665a4abe48625460e5ce0b51a`；本轮新增脚本、V88 JSON、报告。
- `.omp/motifgraphsid-loop-state.json` 将写入：`enabled=true`、`iteration=92`、`maxIterations=100`、`status="continue"`、`pendingContinuation=false`、`lastCommit`/`lastResultCommit` 本轮 SHA、`lastResult` v88 v6–v20 边界测试执行摘要、`decision`（10/10 trees 70/70 passed；v6–v20 legacy 无 stopgrad common 测试记录；v41 仍 strict-clean 最佳）。
- `nextHypothesis`（第 93 轮）：**v89 diagnostic** — 对剩余 strict-clean 候选树 v31/v32/v33/v34/v35/v36/v37/v47 执行同样聚焦边界测试执行审计（这些较新臂具备 stop-gradient prototype 测试；按 common readout/STE/Huber/disabled/wiring + common stop-gradient detach + mechanism-specific 边界测试执行）；不跑全量 suite/benchmark，不启动训练；调用 Stage4 MCP，输出 V89 JSON/report；保持 `status="continue"` 直到第 100 轮。
