# MotifGraphSID v87 诊断：v21–v28 旧机制家族的聚焦边界测试执行审计

状态：**diagnostic-only；未启动正式 Stage2/Stage3 训练；未读取 `train/valid/test.parquet` 标签；未运行全量 benchmark。**
轮次：91/100（双曲限定 next-item ranking 的新 prompt）。
输出：

- 脚本：`results/research/motifgraphsid/audit_v87_boundary_test_execution.py`
- JSON：`results/research/motifgraphsid/V87_BOUNDARY_TEST_AUDIT.json`
  - sha256：`da13479e9529883076122174580f35a92a5933d2f74ff8e09ffef0f25098488e`
- 本报告：`results/research/motifgraphsid/V87_REPORT.md`

---

## 1. 上一轮复核与起始状态

- 起始 HEAD：`e5c7233a6813de98dd47b2b11fd3f76c1130194a`，工作区干净。
- 起始 `.omp/motifgraphsid-loop-state.json`：`iteration=91`、`maxIterations=100`、`status=continue`、`pendingContinuation=false`。
- 上轮 v86 结果：strict-clean arms v29/v30/v39/v42/v43/v45 共 6 树，48/48 selected boundary tests passed，0 failed/errors；多 ranking-only 机制家族 runtime 边界验证通过。
- 本轮对旧机制家族 strict-clean 树 v21/v22/v23/v24/v25/v26/v27/v28 做聚焦边界测试执行审计。

---

## 2. Stage4 MCP 诊断结果

本轮实际调用：

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v21_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

- 退出码：`0`
- Bundle：`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v21_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/0bebac983ef8_5ac79efa7647/collect.json`
- SHA-256：`b24cfb900f8d2a3bee3327a5df24af9990339fcfe1c8fc361ed32f152af52189`

| validation paired (v21 vs v3) | v21 hits | v3 hits | delta_pp | McNemar p | bootstrap CI95 | discordant |
|---|---:|---:|---:|---:|---|---|
| top-10 | 1370 | 806 | **+2.2803** | `3.040e-67` | `[2.0296, 2.5350]` | 810/246 |
| top-5 | 1187 | 612 | **+2.3247** | `7.869e-91` | `[2.0943, 2.5754]` | 726/151 |
| top-1 | 330 | 270 | **+0.2426** | `0.01405` | `[0.0726, 0.4326]` | 319/259 |

SID layers / target geometry：
- v21 candidate global：L1 distinct `226` / collision `.977222`；L2 `7230` / `.271316`；L3 `9739` / `.018444`；full `9922` / `0`；
- migration same_fraction：L1 `.003225`，L2 `0`，L3 `0`，full `0`；
- target overlap@10 `0.2688`，valid mask agreement `1.0`；
- v21 effrank `6.3639` vs v3 `25.3130`；mean pair cos `.005237` vs `.114722`；
- v21 Stage3 R@10 `.101041` 低于 v41 `.106168`；其 target effective rank 低（对应此前 high-effrank/branch-closure 观察）。

---

## 3. v87 聚焦边界测试执行结果（8/8 trees, 59/59 passed）

运行方式：`genrec_env_v2` Python 3.9 下逐候选树 cwd 运行 `python3.9 -m pytest -q -p no:cacheprovider <selectors>`；环境 `PYTHONDONTWRITEBYTECODE=1`、`CUDA_VISIBLE_DEVICES=""`；仅跑选定边界测试，不跑全量 suite/训练。

| version | selected | passed | failed | errors | skipped | rc | wall_time_s | legacy_no_stopgrad_test |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v21 | 7 | 7 | 0 | 0 | 0 | 0 | 6.454 | true |
| v22 | 7 | 7 | 0 | 0 | 0 | 0 | 6.145 | true |
| v23 | 7 | 7 | 0 | 0 | 0 | 0 | 7.048 | true |
| v24 | 7 | 7 | 0 | 0 | 0 | 0 | 6.014 | true |
| v25 | 7 | 7 | 0 | 0 | 0 | 0 | 6.119 | false |
| v26 | 8 | 8 | 0 | 0 | 0 | 0 | 5.958 | false |
| v27 | 8 | 8 | 0 | 0 | 0 | 0 | 6.079 | false |
| v28 | 8 | 8 | 0 | 0 | 0 | 0 | 6.024 | false |

合计：selected `59`，passed `59`，failed `0`，errors `0`，skipped `0`；`passed_trees` 包含全部 8 树，`failed_trees=[]`，`all_passed=true`；各树 wall time 合计约 `49.84s`，脚本总耗时约 `50.6s`。

### 3.1 共同测试

所有 8 树共同运行：
- `tests/test_motifgraphsid_grad.py::test_structure_distillation_loss_reaches_readout_and_encoder`
- `tests/test_motifgraphsid_grad.py::test_cumulative_quantized_forward_value_and_ste_backward`
- `tests/test_motifgraphsid_grad.py::test_structure_loss_is_disabled_with_zero_weight_and_empty_mask`
- `tests/test_motifgraphsid_grad.py::test_huber_formula_matches_reference`
- `tests/test_trainer_wiring.py::test_fixed_structure_weight_and_switch_gate`

v25/v26/v27/v28（具备 stop-gradient prototype 机制）额外共同运行：
- `tests/test_motifgraphsid_grad.py::test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor`

**覆盖差异（明确记录）**：v21–v24 早于 stop-gradient prototype 机制，测试文件中不定义 `test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor`（V84 已记录 19 个早期臂缺少该测试）；本轮对它们仅运行实际存在的 common readout/wiring + mechanism-specific boundary 测试，不伪造或跳过缺失名称。

### 3.2 各树 mechanism-specific tests

- v21：`test_hyperbolic_view_fusion_logits_uses_lorentz_distance_and_self_masks`、`test_hyperbolic_view_fusion_training_reduces_loss_and_exports_unit_coords`
- v22：`test_scale_hyperbolic_fusion_radial_depth_scales_directions_and_backprops`、`test_hyperbolic_view_fusion_with_radial_depth_reduces_loss_and_exports_radii`
- v23：`test_self_ranked_hyperbolic_view_fusion_logits_masks_self_and_backprops`、`test_self_ranked_hyperbolic_view_fusion_training_reduces_loss_without_candidate_table`
- v24：`test_apply_fusion_additive_residual_adds_and_backprops`、`test_hyperbolic_view_fusion_with_additive_residual_reduces_loss_and_exports_adapter`
- v25：`test_stop_gradient_prototype_hyperbolic_view_fusion_training_reduces_loss`（以及共同 stop-gradient detach/backprop 测试）
- v26：`test_dual_prototype_hyperbolic_logits_combines_table_and_stopgrad_prototypes`、`test_dual_prototype_hyperbolic_view_fusion_training_reduces_loss`
- v27：`test_dual_geometry_hyperbolic_logits_combines_euclidean_table_and_lorentz_prototype`、`test_dual_geometry_hyperbolic_view_fusion_training_reduces_loss`
- v28：`test_poe_dual_geometry_hyperbolic_logits_sums_euclidean_table_and_lorentz_prototype`、`test_poe_dual_geometry_hyperbolic_view_fusion_training_reduces_loss`

结论：v21–v28 旧机制家族的边界测试在当前环境全部通过；无失败/回归。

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

- v87 边界测试脚本实际执行成功：`exit 0`（约 50.6s；8/8 trees，59/59 selected tests passed）。
- 必须的 Stage4 MCP `stage4_collect` v21 vs v3 调用成功：`exit 0`，bundle sha256 `b24cfb900f8d2a3bee3327a5df24af9990339fcfe1c8fc361ed32f152af52189`。
- 未启动正式 Stage2/Stage3 训练；未读取 parquet 标签；未跑全量 benchmark；未修改候选树源码。
- 提交前运行 `python3 tools/commit_guard.py`；最终 commit 与推送 gate 结果见当轮最终汇报。

---

## 6. 状态与下一步

- 起始 HEAD：`e5c7233a6813de98dd47b2b11fd3f76c1130194a`；本轮新增脚本、V87 JSON、报告。
- `.omp/motifgraphsid-loop-state.json` 将写入：`enabled=true`、`iteration=91`、`maxIterations=100`、`status="continue"`、`pendingContinuation=false`、`lastCommit`/`lastResultCommit` 本轮 SHA、`lastResult` v87 v21–v28 边界测试执行摘要、`decision`（8/8 trees 59/59 passed；v21–v24 按 legacy 覆盖差异记录、v25–v28 含 stop-gradient 共同测试；v41 仍 strict-clean 最佳）。
- `nextHypothesis`（第 92 轮）：**v88 diagnostic** — 对剩余旧机制 strict-clean 候选树 v6/v8/v9/v10/v11/v15/v16/v18/v19/v20 执行同样聚焦边界测试执行审计（这些早期臂无 stop-gradient prototype 测试，按可用 common readout/wiring + mechanism-specific 边界测试执行并明确记录覆盖差异）；不跑全量 suite/benchmark，不启动训练；调用 Stage4 MCP，输出 V88 JSON/report；保持 `status="continue"` 直到第 100 轮。
