# MotifGraphSID v80 诊断：next-item-ranking-only 双曲范围与历史臂审计

状态：**diagnostic-only；未启动正式 Stage2/Stage3 训练；未读取 `train/valid/test.parquet` 标签。**
轮次：84/100（按操作者要求跳过第 83 轮；上一轮已由操作者将迭代 prompt 收紧为“双曲仅限 next-item ranking”，见 commit `6406abb89008b01eda1523c340f2e9f5aa4af529`；OMP 已重启，磁盘 prompt 已确认生效）。
输出：

- 脚本：`results/research/motifgraphsid/audit_v80_next_item_ranking_scope.py`
- JSON：`results/research/motifgraphsid/V80_NEXT_ITEM_RANKING_SCOPE_AUDIT.json`
  - sha256：`a4c8c8d7d2611912846d8873b4d595794cf49de89b939e6ce1d9ba2e9cd5efa3`
- 本报告：`results/research/motifgraphsid/V80_REPORT.md`

---

## 1. 起始状态与范围变更

- 起始 HEAD：`6406abb89008b01eda1523c340f2e9f5aa4af529`（`chore(motifgraphsid): restrict hyperbolic iteration prompt to next-item ranking`），工作区干净。
- 起始 `.omp/motifgraphsid-loop-state.json`：`iteration=83`、`maxIterations=100`、`status=continue`、`pendingContinuation=false`；操作者要求直接跳过第 83 轮，以新 prompt 进入第 84 轮。
- 新 prompt 的核心研究目标：在 v3 基础上实现**仅用于 next-item ranking 的双曲机制**；双曲几何只能进入下一商品排序分数/排序损失训练，禁止进入 RQ-VAE 累积量化向量的读出监督、SID/量化 target 的双曲投影以及 SID 分层/碰撞目标本身。
- 本轮仍然要求调用 Stage4 MCP；实际调用了 `mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v41_hyperbolic_rq --baseline TIGER_2018_motifgraphsid_v3_rq` 与 `mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v75_hyperbolic_rq --baseline TIGER_2018_motifgraphsid_v3_rq`，两者退出码均为 `0`。

---

## 2. Stage4 MCP 诊断结果

### 2.1 in-scope 最佳臂 v41 vs v3

- Bundle：`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v41_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`
- bundle sha256：`abd88d1e263fad74abbb4f343869ed90b50f67944232e6fa189852be2b29fc5d`

Validation paired（`n=24734`）：

| level | v41 hits | v3 hits | delta | delta_pp | McNemar p | bootstrap CI95 (pp) | discordant (v41-only/v3-only) |
|---|---:|---:|---:|---:|---:|---|---|
| top-10 | 1485 | 806 | +0.027452 | **+2.7452** | `2.019e-121` | `[2.5026, 2.9636]` | 806 / 127 |
| top-5 | 1337 | 612 | +0.029312 | **+2.9312** | `9.354e-164` | `[2.6967, 3.1697]` | 782 / 57 |
| top-1 | 513 | 270 | +0.009825 | **+0.9825** | `5.146e-27` | `[0.8086, 1.1564]` | 384 / 141 |

SID 分层结果（v41 vs v3）：

| level | v41 distinct | v41 collision | v3 distinct | v3 collision | bucket migration same_fraction |
|---|---:|---:|---:|---:|---:|
| L1 | 138 | 0.986092 | 46 | 0.995364 | 0.004838 |
| L2 | 6569 | 0.337936 | 4276 | 0.569039 | 0.0 |
| L3 | 9590 | 0.033461 | 9482 | 0.044346 | 0.0 |
| full | 9922 | 0.0 | 9922 | 0.0 | 0.0 |

Target geometry（v41 vs v3）：

- `neighbor_overlap_at_10_vs_baseline = 0.4694`
- `valid_mask_agreement = 1.0`，valid `9885/9922`
- v41：`effective_rank = 24.600`、`mean_pairwise_cos = 0.036604`、`norm_min/max = 0.99999989 / 1.00000011`
- v3：`effective_rank = 25.313`、`mean_pairwise_cos = 0.114722`、`norm_min/max = 0.99999988 / 1.00000011`

### 2.2 最新臂 v75 vs v3（out-of-scope 对照）

- Bundle：`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v75_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`
- bundle sha256：`7fdeff9b98df2ea47ef9f598fa02d651c7f4a960c79e2dd905aed3df33a27a55`（与上轮一致）
- v75 冻结复用 v41 target，因此 validation paired / target geometry 与 v41 完全相同（top-10 `1485 vs 806`, `+2.745pp`）。
- 但 v75 属于 quantization-hyperbolic 越界臂，且 export manifest 记录 `rewritten_from_checkpoint=true`、`original_differing_items=182`（已知异常）；其正式 Stage3 `R@10=0.100840`，不作为新范围内有效机制证据。

---

## 3. v80 scope audit：历史臂分类与证据完整性

### 3.1 覆盖与分类

- 发现 `STAGE3_RESULT_*.json` 共 **63** 个；其中 **61** 个含 `stage2_provenance` 并完成审计；`v2` / `v2_aligned` 两个旧文件无 provenance，作为 legacy 跳过。
- 61 个审计臂的分类（严格按新 prompt 的“双曲仅进入 next-item ranking”边界）：

| scope category | 数量 | 含义 | 该类别最佳臂 | 最佳 R@10 |
|---|---:|---|---|---:|
| `ranking_only` | 43 | 双曲只进入 motif-fusion next-item ranking/teacher 训练；导出原始 fused 坐标，RQ-VAE 读出为纯 Huber、量化/Sinkhorn 规则不变 | v41 | 0.106168 |
| `baseline_euclidean` | 3 | v3 基线及 v4/v5 欧氏 target-scale/候选先验退化臂 | v3 | 0.104109 |
| `readout_hyperbolic` | 12 | 在 RQ-VAE 读出监督中加入 Lorentz/unit-shell 双曲项（新 prompt 不允许） | v54 | 0.105482 |
| `target_transform_hyperbolic` | 2 | 对导出 target 做双曲/切空间等距后处理（v72 geodesic midpoint、v74 Hadamard tangent isometry） | v72 | 0.101001 |
| `quantization_hyperbolic` | 1 | 把 RQ-VAE codebook 量化距离改为双曲距离（v75，且 export rewrite） | v75 | 0.100840 |

### 3.2 完整性检查（无 parquet 标签）

- `sid_sha256`：61/61 与磁盘 `item_sids.json` 实际 sha256 一致。
- target 文件存在且 sha256：61/61 与 provenance 记录一致。
- export manifest：61/61 存在；`rewritten_from_checkpoint=true` 仅 **v75**（`original_differing_items=182`、`differing_items=0`、`tokens_match=true`），与已知 export anomaly 一致。
- 前三层 catalogue 指标（L1/L2/L3 distinct/collision、entropy、conditional-G3、refinement gain）与持久化 `stage2_metrics` 记录一致：**0** 个 primary integrity issue。
- Stage3 `layer_hits.full / n_eval` 与 `test_R@10` 一致：0 个 mismatch。
- 发现 2 个历史记录口径差异（不改变本轮排序结论）：
  1. **v26–v33（8 臂）** 的 `stage2_metrics` 记录中 `distinct_full` 等于 3-level distinct（例如 v29 记录 `9443`），而保存的 `item_sids.json` 的 4-code 唯一数为 `9922`、`l4_collision=0.0` 与记录一致；这是历史字段标签口径问题，前三层指标与 Stage3 结果均一致。
  2. `max_bucket_by_level` 有两套口径：55 个臂是 **codebook symbol max frequency**（逐 code 列），6 个近期臂（v66/v68/v70/v72/v74/v75）是 **prefix max bucket**；脚本分别保存 `codebook_symbol_max_frequency_by_level` 与 `prefix_max_bucket_by_level`，不混淆。

### 3.3 in-scope `ranking_only` Top-15（按 Stage3 test R@10）

| rank | arm | R@10 | R@5 | NDCG@10 | full hits | target outer-val top10 | target train top10 | target effrank |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | v41_hyperbolic | **0.106168** | 0.084733 | 0.077928 | 2630 | 0.096047 | 0.240802 | 24.60 |
| 2 | v38_hyperbolic | 0.104796 | 0.084248 | **0.078136** | 2596 | 0.095845 | 0.257176 | 25.92 |
| 3 | v40_hyperbolic | 0.104190 | 0.084208 | 0.076839 | 2581 | 0.095198 | 0.264737 | 26.31 |
| 4 | v29_hyperbolic | 0.103544 | 0.083118 | 0.076476 | 2565 | 0.100740 | 0.180036 | 17.94 |
| 5 | v30_hyperbolic | 0.103020 | 0.081826 | 0.075077 | 2552 | 0.099769 | 0.222065 | 22.62 |
| 6 | v44_hyperbolic | 0.103020 | 0.083078 | 0.076176 | 2552 | 0.094348 | 0.208701 | 21.64 |
| 7 | v70_hyperbolic | 0.102656 | 0.082553 | 0.076224 | 2543 | 0.096007 | 0.245330 | null |
| 8 | v28_hyperbolic | 0.102535 | 0.082432 | 0.076366 | 2540 | 0.102902 | 0.204698 | 22.56 |
| 9 | v48_hyperbolic | 0.102051 | 0.082472 | 0.075409 | 2528 | 0.096088 | 0.235748 | 23.99 |
| 10 | v27_hyperbolic | 0.101889 | 0.082311 | 0.076041 | 2524 | 0.102821 | 0.177246 | 17.91 |
| 11 | v31_hyperbolic | 0.101728 | 0.080736 | 0.074528 | 2520 | 0.099324 | 0.177691 | 15.85 |
| 12 | v45_hyperbolic | 0.101728 | 0.081907 | 0.074840 | 2520 | 0.096775 | 0.241570 | 24.61 |
| 13 | v36_hyperbolic | 0.101364 | 0.081786 | 0.075049 | 2511 | 0.098839 | 0.164874 | 15.31 |
| 14 | v43_hyperbolic | 0.101163 | 0.080615 | 0.075336 | 2506 | 0.096492 | 0.246018 | 24.88 |
| 15 | v21_hyperbolic | 0.101041 | 0.080252 | 0.074593 | 2503 | 0.091030 | 0.131197 | 6.36 |

out-of-scope readout 对照 Top-5：v54 `0.105482`、v60 `0.103827`、v55 `0.102777`、v50 `0.102656`、v53 `0.102293`；均未超过 v41。v54 是 readout-hyperbolic 中最好者，但仍比 v41 低 `0.069pp`，且在新 prompt 下 readout 双曲项不被允许。

### 3.4 Target-builder ranking 诊断与 Stage3 的关系

对 43 个 `ranking_only` 臂中有 direct builder ranking stats 的 41 个臂（outer validation top10 / training top10 vs Stage3 `R@10`）做 Spearman 相关：

| 变量 | n | Spearman rho | p |
|---|---:|---:|---:|
| target builder outer-validation top10 vs Stage3 R@10 | 41 | **+0.3428** | `0.0282` |
| target builder training top10 vs Stage3 R@10 | 41 | -0.2503 | `0.1144` |

解释：held-out next-item ranking 质量（outer-validation top10）与下游 Stage3 R@10 有中等正相关，而单纯训练集拟合（training top10）不呈正相关；但 v29 的 outer-val top10 `0.10074` 高于 v41 的 `0.09605`，其 Stage3 R@10 仍低于 v41（`0.103544` vs `0.106168`），说明该信号是参考性而非单调决定性的，不能只靠 target validation top10 选机制。

---

## 4. 双曲假设与机制诊断结论

1. **v41 是当前新范围下的最佳臂**：Stage3 test R@10 `0.106168` vs v3 `0.1041095`（`+0.2059pp`），R@5 `0.084733` vs `0.0836428`（`+0.1090pp`），NDCG@10 `0.077928` vs `0.0759519`（`+0.1976pp`），full hits `2630` vs `2579`（`+51`）。
2. **v41 的机制完全落在新边界内**：四个 motif view（P4/K1,3/C4）经 masked attention ViewFusion 得到 unit fused directions；训练目标是 full-catalog 9913 Euclidean CE + valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE + unit-weight attention-weighted Euclidean reverse-consensus KL；导出的是 raw fused unit directions；RQ-VAE 仍使用纯 Huber readout、Euclidean quantization 和原 Sinkhorn 规则，没有双曲 readout/quantization/target transform。
3. **新范围外历史臂不能作为下一步模板**：readout-hyperbolic（v50–v68）无一超过 v41；target-transform（v72/v74）低于 v41；quantization-hyperbolic（v75）不仅低于 v41，而且已知 export rewrite 异常。
4. **in-scope ranking-only 分支已覆盖大量双曲排序变体**：从 v6–v48 到 v70，包含 radial/light-cone、dual-prototype、dual-geometry、reverse-consensus、attention-weighted consensus、entropy-radial、hyperbolic reverse-consensus 等；v41 仍是最高 R@10，v38 仍是最高 NDCG@10（`0.078136`）。因此本轮不强行启动一个重复或缺乏证据的新正式训练。

---

## 5. next-item-ranking-only 规格/边界（用于后续候选）

后续候选允许的双曲排序通路（c=1 Lorentz origin tangent chart）：

$$
d_{\mathbb H,c=1}(u,v)=
2\,\operatorname{asinh}\!\sqrt{
\sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)
+\frac12\sinh\|u\|\sinh\|v\|\,(1-\cos\angle(u,v))
+\varepsilon^2
},\qquad \varepsilon=10^{-6}
$$

允许的排序 logits 与训练损失形式：

$$
s_{ij}=-d_{\mathbb H,c=1}(z_i^{\text{fused}},\,\operatorname{detach}(z_j^{\text{prototype}})),
\qquad
\mathcal L_{\text{ranking}}=\operatorname{CE}_{\text{Euclid}}+\operatorname{CE}_{\text{Lorentz prototype}}+\lambda_{\text{rev}}\mathcal L_{\text{reverse consensus}}
$$

其中 $\lambda_{\text{rev}}=1$ 固定、无新增可调超参；stop-gradient 边界是 prototype / teacher / 固定 target 不接收梯度，只有 fused anchor 的排序梯度进入 ViewFusion 参数。

必须保持的 RQ-VAE/Stage2 边界（不得被双曲项改写）：

$$
\mathcal L_{\text{struct}}=w\,\operatorname{Huber}_{\delta=1}(\operatorname{head}(q),\,t),\quad
w=0.05,\ \delta=1,
$$

`q = q1 + q2 + q3` 仍是 RQ-VAE 累积量化向量；量化距离仍为欧氏 squared distance；L1/L2 仍是 argmin、L3 仍是 Sinkhorn（`epsilon=0.003`、`iters=50`、`center_distance`）；`t` 仍是 raw fused unit target，不经 exp/log 或切空间投影后处理；不得在 readout 加双曲 residual/prototype loss，不得把 quantization cost 换成双曲距离，也不得用双曲几何直接改写 SID collision/entropy 目标。

---

## 6. 执行与测试结果

- 审计脚本实际执行成功：`exit 0`，耗时约 `4.3s`；61 个审计臂完整性检查通过（primary integrity issues `0`），legacy 跳过 2 个，secondary 历史口径说明 8 个臂。
- Stage4 MCP 调用成功：v41 vs v3 `exit 0`，bundle sha256 `abd88d1e263fad74abbb4f343869ed90b50f67944232e6fa189852be2b29fc5d`；v75 vs v3 `exit 0`，bundle sha256 `7fdeff9b98df2ea47ef9f598fa02d651c7f4a960c79e2dd905aed3df33a27a55`。
- 未建立新候选树，因此本轮无候选树 TDD 测试；未启动正式 Stage2/Stage3 训练；未读取 parquet 标签。
- Prompt 修改已提交并推送：`6406abb89008b01eda1523c340f2e9f5aa4af529`（新 prompt 源文件检查与 `session_stop` 生成测试均通过；OMP 重启后磁盘源码已生效）。

---

## 7. Stage2 / Stage3 结果（本轮无新增正式训练）

- 当前最佳：**v41** — `R@10=0.106168`、`R@5=0.084733`、`NDCG@10=0.077928`，full hits `2630`。
- v3 基线：`R@10=0.1041095`、`R@5=0.0836428`、`NDCG@10=0.0759519`，full hits `2579`。
- v38：`R@10=0.104796`、`NDCG@10=0.078136`（历史最佳 NDCG@10）。
- `base_rq` R@10 `0.094663`；`beh_rq` R@10 `0.103585`。
- v75 正式 Stage3 `R@10=0.100840` 继续标记为 quantization-hyperbolic/out-of-scope + export rewrite invalid，不作为新范围证据。

---

## 8. 本轮状态与下一步

- 起始 HEAD：`6406abb89008b01eda1523c340f2e9f5aa4af529`；本轮提交将包含 `audit_v80_next_item_ranking_scope.py`、`V80_NEXT_ITEM_RANKING_SCOPE_AUDIT.json`、`V80_REPORT.md`。
- `.omp/motifgraphsid-loop-state.json` 将写入：`enabled=true`、`iteration=84`、`maxIterations=100`、`status="continue"`、`pendingContinuation=false`、`lastCommit`/`lastResultCommit` 本轮 SHA、`lastResult` v80 scope audit 摘要、`decision`（v41 仍是新范围最佳；禁止双曲 readout/quantization/target-transform；不再启动重复机制/seed 正式训练）。
- `nextHypothesis`（第 85 轮）：**v81 diagnostic/spec** — 针对 in-scope ranking-only 臂（v41/v38/v40/v29/v44/v48/v70）做 held-out next-item ranking 信号归因的可复算诊断：汇总已保存 builder outer-validation/training top-k 与 Stage4 paired validation（通过 `mcp__stage4_validation_paired` / `mcp__stage4_collect` 获取），检验 `outer_validation_top10` 与 Stage3 R@10 的中等相关是否由 target effective rank/attention 分布驱动；若发现单一未试过的 ranking-only 耦合有清晰数学理由，则写出 v76 候选的完整公式、stop-gradient 边界与守恒条件供后续实现，否则继续 closure 证据审计；不启动重复 formal Stage2/Stage3。
