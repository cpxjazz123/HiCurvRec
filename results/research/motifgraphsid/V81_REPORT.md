# MotifGraphSID v81 诊断：in-scope ranking-only 的 held-out next-item ranking 信号归因

状态：**diagnostic-only；未启动正式 Stage2/Stage3 训练；未读取 `train/valid/test.parquet` 标签。**
轮次：85/100（新 prompt 已生效：双曲几何严格限定在 next-item ranking；禁止双曲 readout/quantization/target-transform）。
输出：

- 脚本：`results/research/motifgraphsid/audit_v81_ranking_signal_attribution.py`
- JSON：`results/research/motifgraphsid/V81_RANKING_SIGNAL_ATTRIBUTION.json`
  - sha256：`8c9785d5c77d9076afedc469770cd4597cd258149e7e51db07bfe84e45bc8e93`
- 本报告：`results/research/motifgraphsid/V81_REPORT.md`

---

## 1. 上一轮复核与起始状态

- 起始 HEAD：`6770dc63be2aa9cf7dd2753e7626a1a878ef9133`，工作区干净。
- 起始 `.omp/motifgraphsid-loop-state.json`：`iteration=85`、`maxIterations=100`、`status=continue`、`pendingContinuation=false`。
- 上轮 v80 scope audit：61 个 provenance 臂中 43 个为 `ranking_only`（in-scope），v41 仍是 in-scope 最佳（R@10 `0.106168`）；v80 发现 ranking-only builder `outer_validation_top10` 与 Stage3 R@10 呈中等正相关（n=41, rho `+0.3428`, p `.0282`），而 training top10 不呈正相关（rho `-0.2503`）。
- 本轮目标：检查这个 held-out ranking 信号是否由 target effective rank / target geometry / attention / consensus 结构驱动；判断是否有单一未试过的 in-scope ranking-only 双曲耦合值得写成 v76 候选规格。

---

## 2. Stage4 MCP 诊断结果

本轮按要求调用：

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v29_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

退出码 `0`；新生成 bundle：

- `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v29_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/77805c5d7136_5ac79efa7647/collect.json`
- sha256：`4e53d45e9f3f74cd673aa5f795328c0f75b4c671a2a0812956649b352a72c06e`

v29 vs v3 validation paired（n=24734）：

| level | v29 hits | v3 hits | delta_pp | McNemar p | bootstrap CI95 | discordant |
|---|---:|---:|---:|---:|---|---|
| top-10 | 1525 | 806 | **+2.9069** | `3.989e-113` | `[2.6563, 3.1415]` | 864/145 |
| top-5 | 1344 | 612 | **+2.9595** | `2.374e-152` | `[2.7290, 3.2102]` | 814/82 |
| top-1 | 510 | 270 | **+0.9703** | `3.259e-26` | `[0.8045, 1.1482]` | 384/144 |

v29 SID 分层：L1 distinct `64`/collision `.993550`，L2 `5076`/`.488410`，L3 `9443`/`.048277`，full `9922`/`0`；bucket migration same_fraction：L1 `.042330`，L2 `.000504`，L3 `0`，full `0`。
v29 target geometry：overlap@10 `0.4203`，effrank `17.9370`，mean pairwise cos `.130763`，mask agreement `1.0`。

### Top in-scope ranking-only 臂的 Stage4 汇总（使用已有 bundle 读取）

| arm | Stage3 R@10 | validation top10 hits (vs v3) | delta_pp | p | target effrank | overlap@10 | bundle sha256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---|
| v41 | **0.106168** | 1485 | +2.7452 | `2.019e-121` | 24.600 | 0.4694 | `abd88d1e...` |
| v38 | 0.104796 | 1472 | +2.6926 | `1.164e-121` | 25.917 | 0.5143 | existing |
| v40 | 0.104190 | 1474 | +2.7007 | `7.786e-123` | 26.312 | 0.5217 | existing |
| v29 | 0.103544 | **1525** | **+2.9069** | `3.989e-113` | 17.937 | 0.4203 | `4e53d45e...` |
| v44 | 0.103020 | 1462 | +2.6522 | `1.168e-115` | 21.645 | 0.4652 | existing |
| v70 | 0.102656 | 1481 | +2.7290 | `8.672e-122` | 24.988 | 0.4769 | existing |
| v48 | 0.102051 | 1484 | +2.7412 | `3.252e-120` | 23.988 | 0.4514 | existing |

关键观察：7 个 top in-scope 臂的 Stage4 validation top10 hits 与 Stage3 R@10 几乎不相关（Spearman rho `+0.0357`, `p=0.9394`）。v29 的 validation top10 最高（1525），但 Stage3 R@10 低于 v41；v48 的 validation top10（1484）也略低于 v41（1485），而 Stage3 R@10 低 `.412pp`。说明 validation target retrieval 的绝对差值并不能直接仲裁 top 臂。

---

## 3. v81 信号归因结果（43 个 in-scope ranking-only 臂，complete-case n=41）

### 3.1 简单 Spearman 相关

| 变量对 (n=41) | Spearman rho | p |
|---|---:|---:|
| builder outer-validation top10 vs Stage3 R@10 | **+0.3428** | `0.0282` |
| builder training top10 vs Stage3 R@10 | -0.2503 | `0.1144` |
| **target effective rank (centered) vs Stage3 R@10** | **+0.5271** | **`0.000398`** |
| target mean pairwise cos vs Stage3 R@10 | +0.1212 | `0.4504` |
| target norm CV vs Stage3 R@10 | **-0.4148** | **`0.00701`** |
| outer-validation top10 vs target effective rank | +0.0992 | `0.5374` |
| outer-validation top10 vs target mean pairwise cos | +0.3290 | `0.0357` |
| training top10 vs target effective rank | +0.0063 | `0.9690` |

目标坐标几何由已保存 frozen target npz 的 valid 坐标重新计算（centered covariance effective rank、unit pairwise cosine、norm CV；不读标签）。结果与 v79 的 radial-dispersion 结论文本一致：target effective rank 越高、norm CV 越小，Stage3 R@10 越好。

### 3.2 偏 Spearman 与标准化 OLS：outer-val 信号是否由 target geometry 驱动？

偏 Spearman（rank residualization）：

| 关系 | 控制变量 | partial rho | p |
|---|---|---:|---:|
| outer-val top10 vs R@10 | target effective rank | +0.3436 | `0.0299` |
| outer-val top10 vs R@10 | target mean pairwise cos | +0.3232 | `0.0419` |
| outer-val top10 vs R@10 | builder training top10 | +0.4217 | `0.00672` |
| outer-val top10 vs R@10 | training top10 + target effective rank | +0.4403 | `0.00503` |
| outer-val top10 vs R@10 | target effective rank + mean pairwise cos | +0.3054 | `0.0587` |

标准化 OLS：`Stage3 R@10 ~ z(outer_val_top10) + z(training_top10) + z(target_effrank) + z(target_mean_cos)`（n=41, df=36, R²=`0.6406`）：

| 变量 | standardized beta | SE | t | p |
|---|---:|---:|---:|---:|
| outer-validation top10 | **+0.5386** | 0.1285 | 4.191 | `0.000172` |
| training top10 | **-0.6578** | 0.1363 | -4.827 | `2.54e-5` |
| target effective rank | **+0.3249** | 0.1161 | 2.799 | `0.00819` |
| target mean pairwise cos | **-0.2920** | 0.1275 | -2.291 | `0.0279` |

结论：在全表统计意义上，outer-val top10 的关联不是 effective rank 的简单代理（偏相关仍显著，OLS beta 仍正）；同时 target effective rank 高（且 norm CV 小）是独立正向因素，training top10 则是负向因素（过拟合代理/与目标结构共变）。

### 3.3 按 target effective rank 分组（关键限制）

按中位数 target effective rank (`18.3795`) 分为两组：

| 子集 | n | outer-val top10 vs Stage3 R@10 |
|---|---:|---:|
| 高 effective rank (`>= 18.3795`) | 21 | rho `+0.1352`, `p=0.5590` |
| 低 effective rank (`< 18.3795`) | 20 | rho `+0.5420`, `p=0.0136` |

**关键发现**：outer-val top10 的正相关主要来自低 effective rank 的历史臂；在高质量、高 effective rank 的 in-scope 臂中，outer-val top10 与 Stage3 R@10 没有显著关系（`rho +0.135, p .559`）。同时 7 个 top in-scope 臂的 Stage4 validation paired top10 之间差异很小（1462–1525），且与 Stage3 R@10 不相关（`rho .036, p .939`）。v40 的 target effrank `26.31` 高于 v41 `24.60`，但 Stage3 R@10 低 `.198pp`；v29 validation top10 最高但 effrank `17.94` 最低且 Stage3 低于 v41。因此没有一个可单独解释 top 臂差异的 held-out ranking 信号。

### 3.4 机制 flag 的描述性对比（confounded; 仅诊断）

按实现文本/机制规格提取的 flag（43 臂中 complete-case n=41）：

| flag | yes n | yes mean R@10 | no mean R@10 | yes mean outer-val top10 | no mean outer-val top10 |
|---|---:|---:|---:|---:|---:|
| dual_geometry | 21 | 0.101584 | 0.095455 | 0.098264 | 0.087952 |
| lorentz_prototype | 22 | 0.101618 | 0.095093 | 0.097915 | 0.087813 |
| reverse_consensus | 11 | 0.102168 | 0.097283 | 0.095941 | 0.092241 |
| attention_weighted | 8 | 0.101889 | 0.097795 | 0.095982 | 0.092568 |
| radial | 19 | 0.097177 | 0.099818 | 0.091967 | 0.094328 |
| stop_gradient_prototype | 23 | 0.101208 | 0.095253 | 0.095887 | 0.089843 |

这些是未控制的描述性差异，不能作为因果结论；与 target effective rank / radial 负向规律一致，且没有出现一个未试过的独立 ranking-only 耦合信号。

---

## 4. 双曲假设与机制诊断结论

1. **v41 仍是 in-scope 最佳**：Stage3 R@10 `0.106168`（比 v3 `0.1041095` 高 `+0.2059pp`），R@5 `0.084733`，NDCG@10 `0.077928`，full hits `2630`；v38 仍是 NDCG 最佳 `.078136`。
2. **下阶段机制必须保留高 target effective rank 并避免 norm/radial dispersion**：43 臂中 target effective rank 与 Stage3 R@10 正相关 `rho +.527 p .0004`，norm CV 负相关 `-.415 p .0070`；与 v79 readout radial 负相关结论一致。
3. **outer-val top10 不是 top 臂选择的可靠单独信号**：虽然在全部 41 臂 OLS/偏相关中显著，但高 effective rank 子集内相关消失（`.135 p .559`），且 7 个 top 臂的 Stage4 validation top10 与 Stage3 R@10 不相关（`.036 p .939`）。
4. **本轮没有足够数学证据支持单个未试过的 in-scope ranking-only 双曲耦合**：v41 的 dual-geometry + attention-weighted reverse consensus 已在最优点附近；v38/v40/v44/v48/v70/v29 变体均未超过 v41；不允许通过 readout/quantization/target-transform 双曲项绕开范围限制。因此不强行写 v76 候选或启动正式训练。
5. 下一步应使用已有的 arm-vs-arm Stage4 paired bundles（例如 v41 vs v38、v40 vs v38、v39 vs v38、v42/v43/v44/v45/v47/v48/v70 vs v41）直接比较 held-out next-item ranking 的 paired delta 与 Stage3 delta，判断一致性及是否还有未试 ranking-only 轴。

---

## 5. 公式/规格与改动

本轮新增可复算归因诊断，未修改候选树、训练配置或历史结果。继续沿用 v80 的 next-item-ranking-only 边界：

- 允许双曲仅出现在 motif-fusion next-item ranking logits/loss：
  $$s_{ij}=-d_{\mathbb H,c=1}(z_i^{fused},\operatorname{detach}(z_j^{prototype})),\quad
  d_{\mathbb H,c=1}(u,v)=2\operatorname{asinh}\sqrt{\sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)+\frac12\sinh\|u\|\sinh\|v\|(1-\cos\angle(u,v))+\varepsilon^2},\ \varepsilon=10^{-6}.$$
- RQ-VAE 侧不变：
  $$\mathcal L_{struct}=0.05\,\operatorname{Huber}_{\delta=1}(\operatorname{head}(q),t),\quad q=q_1+q_2+q_3;$$
  raw fused unit target；Euclidean squared quantization；L1/L2 argmin、L3 Sinkhorn (`epsilon=0.003`, `iters=50`) 不变。
- 禁止：双曲 readout/residual、双曲 quantization cost、exp/log/tangent 投影 target 后处理、双曲直接改写 SID collision/entropy 目标。

本轮产物：

- 脚本：`results/research/motifgraphsid/audit_v81_ranking_signal_attribution.py`
- JSON：`results/research/motifgraphsid/V81_RANKING_SIGNAL_ATTRIBUTION.json`（sha256 `8c9785d5c77d9076afedc469770cd4597cd258149e7e51db07bfe84e45bc8e93`）
- 报告：`results/research/motifgraphsid/V81_REPORT.md`

---

## 6. 执行与测试结果

- 归因脚本实际执行成功：`exit 0`（约 1.8s；43 个 ranking-only 臂，完整案例 41）。
- Stage4 MCP `stage4_collect` v29 vs v3 实际调用成功：`exit 0`，新 bundle sha256 `4e53d45e9f3f74cd673aa5f795328c0f75b4c671a2a0812956649b352a72c06e`。
- 未建立新候选树，因此无候选树 TDD 测试；未启动正式 Stage2/Stage3 训练；未读取 parquet 标签。
- 本轮提交前将运行 `python3 tools/commit_guard.py`；最终提交与 gate 结果见当轮最终汇报与 git 记录。

---

## 7. Stage2 / Stage3 结果（本轮无新增正式训练）

- 当前最佳：**v41** — R@10 `0.106168`、R@5 `0.084733`、NDCG@10 `0.077928`、full hits `2630`。
- v3 基线：R@10 `0.1041095`、R@5 `0.0836428`、NDCG@10 `0.0759519`、full hits `2579`。
- v38：R@10 `0.104796`、NDCG@10 `0.078136`（最佳 NDCG@10）。
- `base_rq` R@10 `0.094663`；`beh_rq` R@10 `0.103585`。
- v54 out-of-scope readout-best `0.105482`；v72 target-transform best `0.101001`；v75 quantization/export-invalid `0.100840`。

---

## 8. 状态与下一步

- 起始 HEAD：`6770dc63be2aa9cf7dd2753e7626a1a878ef9133`；本轮将提交新增脚本、JSON、报告。
- `.omp/motifgraphsid-loop-state.json` 将写入：`enabled=true`、`iteration=85`、`maxIterations=100`、`status="continue"`、`pendingContinuation=false`、`lastCommit`/`lastResultCommit` 本轮 SHA、`lastResult` v81 摘要、`decision`（v41 仍 in-scope 最佳；无单一未试 ranking-only 耦合证据；不启动重复正式训练）。
- `nextHypothesis`（第 86 轮）：**v82 diagnostic** — 利用已有 arm-vs-arm Stage4 paired bundles 对 in-scope top ranking-only 臂做直接配对比较（v41 vs v38、v40 vs v38、v39 vs v38、v42/v43/v44/v45/v47/v48/v70 vs v41；必要时调用 `mcp__stage4_validation_paired`/`mcp__stage4_collect`）：提取 validation paired top-k delta/McNemar p/CI、SID 分层 collision/migration、target geometry，并与 Stage3 R@10/NDCG delta 对齐，检验 attention-weighted/uniform/logit-consensus、dual-geometry、prototype、entropy-radial 等 ranking-only 变体是否在 held-out next-item ranking 上有一致增益；仍不启动正式训练。保持 `status="continue"`，直到第 100 轮。
