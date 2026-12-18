# MotifGraphSID v83 诊断：in-scope top ranking-only 候选树源码级边界与 stop-gradient 审计

状态：**diagnostic-only；未启动正式 Stage2/Stage3 训练；未读取 `train/valid/test.parquet` 标签。**
轮次：87/100（双曲限定 next-item ranking 的新 prompt）。
输出：

- 脚本：`results/research/motifgraphsid/audit_v83_source_boundary_audit.py`
- JSON：`results/research/motifgraphsid/V83_SOURCE_BOUNDARY_AUDIT.json`
  - sha256：`4bf54cbab89b3b19e35540a4360700dd4173bfdb55aba3585f7929a0f86d9738`
- 本报告：`results/research/motifgraphsid/V83_REPORT.md`

---

## 1. 上一轮复核与起始状态

- 起始 HEAD：`a13978f6a878cd77029337be04fddbcb7b4cce31`，工作区干净。
- 起始 `.omp/motifgraphsid-loop-state.json`：`iteration=87`、`maxIterations=100`、`status=continue`、`pendingContinuation=false`。
- 上轮 v82 结论：10 个 in-scope arm-vs-arm pair 的 validation top10 delta 与 Stage3 R@10 delta 不相关（rho `+0.067 p .854`；同号 6/10；`rank_consistent_improvements=[]`）；v41 vs v38 是唯一 Stage3 R@10 正向 pair（`+0.1373pp`），但 validation top10 不显著（`+0.0526pp p=.2944`）且 top1 `-0.2224pp p=2.47e-6`；v41 仍为 in-scope 最佳。
- 本轮按新 prompt 执行源码级边界与 stop-gradient 审计，包含：
  - v3 基线参照；
  - 6 个 in-scope top ranking-only 候选树：v38/v40/v41/v44/v48/v70；
  - 候选树专属测试覆盖、运行源码快照一致性；
  - 必须的 Stage4 MCP 调用。

本轮实际调用 Stage4 MCP：

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v41_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

退出码 `0`；bundle：`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v41_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`，sha256 `abd88d1e263fad74abbb4f343869ed90b50f67944232e6fa189852be2b29fc5d`。

Stage4 v41 vs v3 摘要（本轮调用结果）：
- validation paired top10：`1485 vs 806`，`+2.7452pp`，`p=2.019e-121`，CI95 `[2.5026, 2.9636]pp`，discordant `806/127`；
- top5：`1337 vs 612`，`+2.9312pp`，`p=9.354e-164`，CI95 `[2.6967, 3.1697]pp`，discordant `782/57`；
- top1：`513 vs 270`，`+0.9825pp`，`p=5.146e-27`，CI95 `[0.8086, 1.1564]pp`，discordant `384/141`；
- SID layers：L1 `138 vs 46` collision `.986092 vs .995364`；L2 `6569 vs 4276` `.337936 vs .569039`；L3 `9590 vs 9482` `.033461 vs .044346`；migration L1 `.004838`，L2/L3/full `0`；
- target geometry：overlap@10 `.4694`，valid mask agreement `1.0`，v41 effrank `24.600` / mean pair cos `.036604` vs v3 effrank `25.313` / `.114722`。

---

## 2. 源码级边界审计结果（7/7 versions, violations=0, clean=true）

### 2.1 全局结论

- 候选树共 6 个（v38/v40/v41/v44/v48/v70），全部 `violations=0`、`all_candidates_boundary_clean=true`。
- 每个候选树 22 个源文件与对应 frozen run snapshot `results/stage2_RQ-VAE/_runs/<run_id>/<arm>/src` 逐文件 sha256 一致（22/22 match；v3 亦 22/22 match）。
- 候选树与 v3 的 **14 个框架/边界文件逐字节一致**：`distances/*`、`losses/*`、`model/*`、`config/train_config.json`、`train_config.py`。
- `structure_distillation_loss` 在 v3 与全部 6 个候选树中 AST sha256 完全相同：`ded0cb47de8f94c87345212d26b99bdb7761bae454bdd048add723d80946e294`（raw sha `67b152b562...`）；函数体内无任何 `hyperbolic`/`lorentz`/`expmap`/`logmap`/`tangent` 标识符。
- `distances/distance.py` 全部为 `NAME="euclidean"`，无 `hyperbolic`/`lorentz` token；trainer 均为 `DISTANCE = build_distance(CONFIG)`，无显式 hyperbolic 量化 metric。
- `train_rqvae.py` 中 `structure_distillation_loss` 仅 3 个调用点（均为 `main`：训练损失 + audit loss + audit swap），且无其他 hyperbolic/lorentz 调用（排除目标加载类 `HyperbolicTarget`）。
- 常量与 v3 一致：`EPOCHS=CONFIG.EPOCHS`、`BATCH_SIZE_PER_RANK=CONFIG.BATCH_SIZE_PER_RANK`、`SEED=CONFIG.SEED`、`SK_EPSILON=CONFIG.SK_EPSILON`、`SK_ITERS=CONFIG.SK_ITERS`、`STRUCTURE_ENABLED=True`、`STRUCTURE_WEIGHT=0.05`、`STRUCTURE_HUBER_DELTA=HUBER_DELTA`。
- `HyperbolicTarget`（v3 为 `MotifTarget`）加载器没有 hyperbolic/expmap/logmap/canonicalize/tangent transform 调用；`tensors()` 只做 `torch.from_numpy(self.coords)` / valid mask 转换。
- 目标构建脚本 `build_target_<version>.py`：
  - 仅通过候选树训练入口进行 ranking 训练（v41 为 `M.train_attention_weighted_reverse_consensus_dual_geometry_view_fusion` line 114）；
  - 导出直接取网络 fused 输出：`coords = fused.detach().cpu().numpy().astype(np.float32)`（line 134），随后只 `coords[~valid] = 0.0`、有限性/单位范数检查与 `np.savez`（line 196）；
  - **无** `expmap0`/`logmap0`/`torch.exp`/`np.exp`/`tanh`/`atanh` transform 调用，无任何切空间投影后处理；校验 `np.allclose(valid_norms, 1.0, atol=1e-5, rtol=0.0)` 通过。
- `motifgraphsid.py` 中保留历史 ranking helper（33–36 个 hyperbolic 命名函数、21–23 个 hyperbolic distance/expmap/logmap 调用点，集中分布在 ranking logits / training 函数中）；审计确认这些调用点的 enclosing function **没有任何** 落在 `structure_distillation_loss`、`compute_target_digest`、`HyperbolicTarget`/`tensores` 或 readout 路径；实际 trainer 只调用 `structure_distillation_loss` 做纯 Huber readout。

### 2.2 每棵树摘要

| version | snapshot files match | boundary files = v3 | structure loss AST sha = v3 | trainer dist assign | trainer hyper calls (excl Target) | builder active training call | builder transform calls | tests / stopgrad / mech tests |
|---|---:|---:|---:|---|---|---|---|---|
| v3（ref） | 22/22 | — | yes (`ded0cb47...`) | `build_distance(CONFIG)` | none | `M.train_view_fusion` line 112 | none | 18 / 0 / 0（baseline 无 hyperbolic 测试） |
| v38 | 22/22 | yes (14/14) | yes (`ded0cb47...`) | `build_distance(CONFIG)` | none | `train_reverse_consensus_consistency_dual_geometry_view_fusion` line 114 | none | 50 / 3 / 4 |
| v40 | 22/22 | yes (14/14) | yes (`ded0cb47...`) | `build_distance(CONFIG)` | none | `train_logit_mean_reverse_consensus_dual_geometry_view_fusion` line 114 | none | 51 / 3 / 3 |
| v41 | 22/22 | yes (14/14) | yes (`ded0cb47...`) | `build_distance(CONFIG)` | none | `train_attention_weighted_reverse_consensus_dual_geometry_view_fusion` line 114 | none | 52 / 4 / 3 |
| v44 | 22/22 | yes (14/14) | yes (`ded0cb47...`) | `build_distance(CONFIG)` | none | `train_attention_weighted_consensus_prototype_dual_geometry_view_fusion` line 114 | none | 53 / 5 / 2 |
| v48 | 22/22 | yes (14/14) | yes (`ded0cb47...`) | `build_distance(CONFIG)` | none | `train_symmetric_entropy_radial_hyperbolic_prototype_view_fusion` line 114 | none | 55 / 7 / 2 |
| v70 | 22/22 | yes (14/14) | yes (`ded0cb47...`) | `build_distance(CONFIG)` | none | `train_attention_weighted_reverse_consensus_hyperbolic_view_fusion` line 114 | none | 55 / 5 / 3 |

### 2.3 边界测试覆盖摘要

所有候选树均包含 4 项基础边界测试（`required_missing=[]`）：

- `test_structure_distillation_loss_reaches_readout_and_encoder`；
- `test_cumulative_quantized_forward_value_and_ste_backward`；
- `test_huber_formula_matches_reference`；
- `test_structure_loss_is_disabled_with_zero_weight_and_empty_mask`；
- 以及通用 stop-gradient prototype detach/backprop 测试 `test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor`。

各候选树 mechanism-specific tests：
- v38：`test_reverse_consensus_consistency_detaches_views_and_table_and_trains_fused_anchor_rows`、`test_reverse_consensus_consistency_dual_geometry_training_reduces_loss` 等 4 项；
- v40：`test_logit_mean_reverse_consensus_uses_mean_view_logits_teacher`、`test_logit_mean_reverse_consensus_consistency_dual_geometry_training_reduces_loss` 等 3 项；
- v41：`test_attention_weighted_reverse_consensus_detaches_views_attention_and_table`、`test_attention_weighted_reverse_consensus_consistency_dual_geometry_training_reduces_loss` 等 3 项；
- v44：`test_attention_weighted_view_consensus_prototypes_and_stop_gradient_logits`、`test_attention_weighted_reverse_consensus_detaches_views_attention_and_table` 等 2 项；
- v48：`test_attention_entropy_radial_prototypes_radii_and_detachment`、`test_symmetric_entropy_radial_prototype_hyperbolic_logits_uses_anchor_and_prototype_radii_and_detaches` 等 2 项；
- v70：`test_hyperbolic_reverse_consensus_loss_formula_masking_and_detachment`、`test_hyperbolic_reverse_consensus_zero_view_attention_is_finite`、`test_hyperbolic_reverse_consensus_training_reduces_loss_and_reports_stats` 共 3 项。

---

## 3. 双曲假设与机制规格

源码审计确认当前 top in-scope 候选的机制边界与 prompt 一致：

- 允许且实际活跃的路径仅为 motif-fusion next-item ranking：
  - `ViewFusion` 输出 unit fused directions；
  - ranking 中使用 c=1 Lorentz tangent-chart 距离
    $$s_{ij}=-d_{\mathbb H,c=1}(z_i^{fused},\operatorname{detach}(z_j^{prototype})),$$
    $$d_{\mathbb H,c=1}(u,v)=2\operatorname{asinh}\sqrt{\sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)+\frac12\sinh\|u\|\sinh\|v\|(1-\cos\angle(u,v))+\varepsilon^2},\ \varepsilon=10^{-6};$$
  - teacher/prototype/attention 在 ranking 辅助项中 detach，梯度只进入 active fused anchor / fusion 参数。
- RQ-VAE 侧保持 v3 原样：
  $$\mathcal L_{struct}=0.05\,\operatorname{Huber}_{\delta=1}(\operatorname{head}(q),t),\quad q=q_1+q_2+q_3;$$
  目标 `t` 是 raw fused unit coordinates（builder `coords = fused.detach().cpu().numpy()` 后仅做 valid mask/数值检查），无 exp/log/tangent 投影后处理；量化距离为 Euclidean squared distance；L1/L2 使用 argmin，L3 使用原 Sinkhorn (`epsilon=0.003`, `iters=50`, `center_distance`)；
- 无任何双曲 readout residual/prototype loss、双曲量化 cost、或双曲直接改写 SID collision/entropy 目标的调用。

本轮为源码边界审计轮，不启动新候选或正式训练。对 in-scope 最优臂的 Stage2/Stage3 参考结论保持：
- **v41**：Stage3 R@10 `0.106168`、R@5 `0.084733`、NDCG@10 `0.077928`、full hits `2630`；
- v3 基线：R@10 `0.1041095`、R@5 `0.0836428`、NDCG@10 `0.0759519`、full hits `2579`；
- v38：R@10 `0.104796`、NDCG@10 `0.078136`（历史最佳 NDCG@10）；
- `base_rq` R@10 `0.094663`，`beh_rq` R@10 `0.103585`；
- out-of-scope 对照：v54 `0.105482`、v72 `0.101001`、v75 `0.100840`（export rewrite invalid）。

---

## 4. 执行与测试结果

- 源码审计脚本实际执行成功：`exit 0`（约 1.75s；7/7 versions，violations `0`，all clean `true`）。
- Stage4 MCP `stage4_collect` v41 vs v3 实际调用成功：`exit 0`；bundle sha256 `abd88d1e263fad74abbb4f343869ed90b50f67944232e6fa189852be2b29fc5d`。
- 未启动正式训练；未读取 parquet 标签；本轮为静态源码/测试/快照审计，未重新执行候选树 pytest（测试覆盖由 AST 静态审计确认）。
- 本轮提交前运行 `python3 tools/commit_guard.py`；最终 commit 与推送 gate 结果见当轮最终汇报。

---

## 5. 状态与下一步

- 起始 HEAD：`a13978f6a878cd77029337be04fddbcb7b4cce31`；本轮新增脚本、JSON、报告。
- `.omp/motifgraphsid-loop-state.json` 将写入：`enabled=true`、`iteration=87`、`maxIterations=100`、`status="continue"`、`pendingContinuation=false`、`lastCommit`/`lastResultCommit` 本轮 SHA、`lastResult` 源码边界审计摘要、`decision`（top 6 in-scope 候选树全部通过源码边界/快照/测试覆盖审计；无越界；不启动重复训练）。
- `nextHypothesis`（第 88 轮）：**v84 diagnostic/spec** — 将源码级 next-item-ranking-only 边界审计扩展到全部 43 个 in-scope `ranking_only` 历史臂的目标构建脚本与候选树：逐一检查每个 `build_target_*.py` 是否存在 exp/log/tangent/canonicalize 等 target 后处理、每个候选树 readout/quantization/Sinkhorn 文件是否与 v3 一致、以及双曲调用是否只出现在 ranking 路径；若发现越界臂则更新 V80 分类与证据，否则完成全量 closure 审计并输出可复算 V84 JSON/report；继续 `status="continue"` 直到第 100 轮。
