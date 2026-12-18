# MotifGraphSID v82 诊断：in-scope ranking-only 臂的 arm-vs-arm Stage4 配对比较

状态：**diagnostic-only；未启动正式 Stage2/Stage3 训练；未读取 `train/valid/test.parquet` 标签。**
轮次：86/100（双曲限定 next-item ranking 的新 prompt）。
输出：

- 脚本：`results/research/motifgraphsid/audit_v82_pairwise_ranking_evidence.py`
- JSON：`results/research/motifgraphsid/V82_PAIRWISE_RANKING_EVIDENCE.json`
  - sha256：`cad8dfd8c80437504d876c03f1ab1bcf3836a7abcca9b64351c41e7d1d8c61fa`
- 本报告：`results/research/motifgraphsid/V82_REPORT.md`

---

## 1. 上一轮复核与起始状态

- 起始 HEAD：`2dcba8b8a957a2b5609c01f652a8a3147e7b9a3c`，工作区干净。
- 起始 `.omp/motifgraphsid-loop-state.json`：`iteration=86`、`maxIterations=100`、`status=continue`、`pendingContinuation=false`。
- 上轮 v81 结论：v41 仍为 in-scope 最佳（Stage3 R@10 `0.106168`）；target effective rank 正向（rho `+0.527 p .0004`）、norm CV 负向（rho `-.415 p .0070`）；outer-val top10 关联集中于低 effrank 臂（高 effrank rho `.135 p .559`）；top-7 Stage4 validation top10 与 Stage3 R@10 不相关（rho `.036 p .939`）；无单一未试 ranking-only 耦合证据。
- 本轮按新 prompt 做直接 arm-vs-arm Stage4 配对比较，检验 consensus/prototype/entropy-radial/hyperbolic reverse-consensus 等 ranking-only 变体是否在 held-out next-item ranking 上有 rank-consistent 改善。

本轮实际调用 Stage4 MCP：

```bash
mcp__stage4_validation_paired --arm TIGER_2018_motifgraphsid_v41_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v38_hyperbolic_rq
```

退出码 `0`；输出：`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v41_hyperbolic_rq/TIGER_2018_motifgraphsid_v38_hyperbolic_rq/4e829b73bb92_65e60300480b/validation_paired.json`（已有 bundle 文件内容一致，工作区无额外未跟踪改动）。

---

## 2. Stage4 pairwise 诊断结果（10/10 pairs audited, missing 0）

### 2.1 Stage3 test 结果（candidate vs baseline）

| family | candidate vs baseline | change | cand R@10 | base R@10 | R@10 delta | R@5 delta | NDCG@10 delta | full hits delta |
|---|---|---|---:|---:|---:|---:|---:|---:|
| consensus vs v38 | v39 vs v38 | dual Euclidean+hyperbolic reverse consensus | .099750 | .104796 | **-0.5046pp** | -0.4562pp | -0.4310pp | -125 |
| consensus vs v38 | v40 vs v38 | logit-mean Euclidean reverse consensus | .104190 | .104796 | **-0.0606pp** | -0.0040pp | -0.1297pp | -15 |
| consensus vs v38 | v41 vs v38 | attention-weighted probability-mean Euclidean reverse consensus | **.106168** | .104796 | **+0.1373pp** | +0.0484pp | -0.0209pp | +34 |
| variant vs v41 | v42 vs v41 | equal dual-consensus reverse consensus | .097489 | .106168 | **-0.8679pp** | -0.5571pp | -0.5620pp | -215 |
| variant vs v41 | v43 vs v41 | attention-weighted logit-consensus teacher | .101163 | .106168 | **-0.5006pp** | -0.4118pp | -0.2592pp | -124 |
| variant vs v41 | v44 vs v41 | attention-weighted view-consensus hyperbolic prototypes | .103020 | .106168 | **-0.3149pp** | -0.1655pp | -0.1752pp | -78 |
| variant vs v41 | v45 vs v41 | dense dual-row reverse consensus | .101728 | .106168 | **-0.4440pp** | -0.2826pp | -0.3088pp | -110 |
| variant vs v41 | v47 vs v41 | asymmetric entropy-radial hyperbolic prototypes | .100840 | .106168 | **-0.5329pp** | -0.4077pp | -0.3603pp | -132 |
| variant vs v41 | v48 vs v41 | symmetric entropy-radial hyperbolic prototypes | .102051 | .106168 | **-0.4118pp** | -0.2261pp | -0.2518pp | -102 |
| variant vs v41 | v70 vs v41 | hyperbolic reverse-consensus consistency | .102656 | .106168 | **-0.3512pp** | -0.2180pp | -0.1704pp | -87 |

### 2.2 Validation paired（candidate vs baseline）

所有 pair 的 `n=24734`；bootstrap CI 单位 pp。

| pair | top10 hits cand vs base | top10 delta | top10 McNemar p | top10 CI95 | top10 discordant | top5 delta / p | top1 delta / p |
|---|---:|---:|---:|---|---|---:|---:|
| v39 vs v38 | 1455 vs 1472 | -0.0687 | `0.0712` | `[-0.1416, 0.0041]` | 31/48 | -0.0121 / .791 | +0.0445 / .379 |
| v40 vs v38 | 1474 vs 1472 | +0.0081 | `0.8854` | `[-0.0485, 0.0647]` | 25/23 | 0.0000 / 1.0 | +0.0485 / .537 |
| v41 vs v38 | 1485 vs 1472 | +0.0526 | `0.2944` | `[-0.0404, 0.1455]` | 72/59 | +0.0485 / .213 | -0.2224 / **2.47e-6** |
| v42 vs v41 | 1481 vs 1485 | -0.0162 | `0.7343` | `[-0.0889, 0.0647]` | 37/41 | -0.0243 / .519 | +0.1092 / .0045 |
| v43 vs v41 | 1490 vs 1485 | +0.0202 | `0.5682` | `[-0.0364, 0.0768]` | 27/22 | +0.0202 / .533 | -0.0283 / .092 |
| v44 vs v41 | 1462 vs 1485 | -0.0930 | `0.1205` | `[-0.1942, 0.0243]` | 89/112 | **-0.6388 / 1.70e-24** | -0.4366 / **9.07e-9** |
| v45 vs v41 | 1494 vs 1485 | +0.0364 | `0.1755` | `[-0.0121, 0.0849]` | 22/13 | 0.0000 / 1.0 | +0.0526 / .117 |
| v47 vs v41 | 1498 vs 1485 | +0.0526 | `0.0789` | `[0.0000, 0.1092]` | 30/17 | +0.0404 / .174 | +0.0283 / .189 |
| v48 vs v41 | 1484 vs 1485 | -0.0040 | `1.0` | `[-0.0607, 0.0647]` | 30/31 | -0.0566 / .098 | +0.0243 / .263 |
| v70 vs v41 | 1481 vs 1485 | -0.0162 | `0.7080` | `[-0.0809, 0.0445]` | 30/34 | -0.0243 / .405 | -0.1172 / **1.54e-5** |

### 2.3 SID 分层 collision/migration 与 target geometry

| pair | L1/L2/L3 collision delta (cand - base) | migration L1 / L2 / L3 same_fraction | overlap@10 vs baseline | target effrank cand / base | mean pair cos cand / base |
|---|---|---:|---:|---|---:|
| v39 vs v38 | -0.0011 / -0.0141 / -0.0031 | .1220 / .0014 / 0 | .8609 | 25.98 / 25.92 | .0365 / .0365 |
| v40 vs v38 | -0.0031 / -0.0298 / -0.0020 | .0348 / .0005 / 0 | .8836 | 26.31 / 25.92 | .0303 / .0365 |
| v41 vs v38 | +0.0003 / +0.0112 / +0.0055 | .0306 / .0001 / 0 | .7423 | 24.60 / 25.92 | .0366 / .0365 |
| v42 vs v41 | 0.0000 / +0.0045 / -0.0039 | .0585 / .0004 / 0 | .8455 | 25.35 / 24.60 | .0360 / .0366 |
| v43 vs v41 | -0.0034 / -0.0438 / -0.0040 | .1018 / .0008 / 0 | .8989 | 24.88 / 24.60 | .0310 / .0366 |
| v44 vs v41 | +0.0045 / +0.0853 / +0.0039 | .0192 / 0 / 0 | .6189 | 21.64 / 24.60 | .0495 / .0366 |
| v45 vs v41 | -0.0002 / -0.0047 / +0.0028 | .1590 / .0014 / 0 | .9316 | 24.61 / 24.60 | .0362 / .0366 |
| v47 vs v41 | -0.0010 / -0.0141 / -0.0003 | .1240 / .0016 / 0 | .9024 | 24.65 / 24.60 | .0356 / .0366 |
| v48 vs v41 | +0.0013 / +0.0267 / +0.0040 | .0874 / .0007 / 0 | .8690 | 23.99 / 24.60 | .0385 / .0366 |
| v70 vs v41 | -0.0004 / -0.0006 / +0.0005 | .1081 / .0011 / 0 | .8497 | 24.99 / 24.60 | .0360 / .0366 |

所有 pair 的 `valid_mask_agreement = 1.0`，SID common items `9922`。

---

## 3. 配对一致性与机制结论

- **Validation paired 与 Stage3 delta 的相关性（n=10 pairs）**：
  - `validation_top10_delta` vs `Stage3_R@10_delta`: Spearman rho **+0.0671**, p **0.8539**；
  - `validation_top10_delta` vs `Stage3_NDCG_delta`: rho +0.1768, p 0.6250；
  - `validation_top5_delta` vs `Stage3_R@10_delta`: rho +0.0183, p 0.9600；
  - `builder_outer_val_top10_delta` vs `Stage3_R@10_delta`: rho -0.3939, p 0.2600；
  - `target_effrank_delta` vs `Stage3_R@10_delta`: rho -0.4061, p 0.2443。
- **方向一致性**：top10 delta 与 Stage3 R@10 delta 同号的 pair 只有 **6/10**（4 个反向）；`rank_consistent_improvements = []`（不存在“validation top10 delta>0 且 p<.05 且 Stage3 R@10 delta>0”的 pair）。
- **唯一 Stage3 R@10 正向 pair 是 v41 vs v38**（+0.1373pp R@10，+0.0484pp R@5，full +34），但：
  - validation top10 delta 仅 +0.0526pp、p 0.2944（CI 跨 0）；
  - validation top1 delta **-0.2224pp, p 2.47e-6**（显著变差）；
  - NDCG@10 delta -0.0209pp；
  - target effrank 24.60 vs 25.92 反而更低，target overlap@10 仅 .7423。
  因此 v41 相对 v38 的 Stage3 R@10 优势并不是由 validation retrieval top10 或 top1 提升解释的。
- **所有 9 个其他 pair 的 Stage3 R@10 与 NDCG@10 均为负 delta**；其中 v44 的 validation top5 `-0.6388pp p=1.70e-24`、top1 `-0.4366pp p=9.07e-9` 与 Stage3 一致恶化；v47 validation top10 略正（+0.0526pp p=.0789）但 Stage3 R@10 下降 `-0.5329pp`，说明 validation target retrieval 的微小正向变化不可作为候选晋级依据。
- **双曲机制诊断结论**：在 next-item-ranking-only 范围内，direct arm-vs-arm held-out ranking 证据不支持任何 consensus/prototype/entropy-radial/hyperbolic reverse-consensus 变体相对 v41 具有 rank-consistent 改善；v41 仍是 in-scope 最佳 R@10 臂（`.106168`），v38 仍是 NDCG@10 最佳（`.078136`）。不启动 v76 候选或正式训练，继续可复算 closure/evidence 审计。

---

## 4. 公式/规格与改动

本轮仅新增可复算配对诊断，不修改候选树、训练配置或历史结果。保持 v80/v81 的 next-item-ranking-only 边界：

- 双曲几何只允许出现在 motif-fusion next-item ranking logits/loss：
  $$s_{ij}=-d_{\mathbb H,c=1}(z_i^{fused},\operatorname{detach}(z_j^{prototype})),\quad
  d_{\mathbb H,c=1}(u,v)=2\operatorname{asinh}\sqrt{\sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)+\frac12\sinh\|u\|\sinh\|v\|(1-\cos\angle(u,v))+\varepsilon^2},\ \varepsilon=10^{-6}.$$
- RQ-VAE 侧保持：
  $$\mathcal L_{struct}=0.05\,\operatorname{Huber}_{\delta=1}(\operatorname{head}(q),t),\quad q=q_1+q_2+q_3;$$
  raw fused unit target、Euclidean squared quantization、L1/L2 argmin、L3 Sinkhorn (`epsilon=0.003`, `iters=50`) 均不变。
- 禁止双曲 readout/residual、双曲 quantization cost、exp/log/tangent 投影 target 后处理、双曲直接改写 SID collision/entropy 目标。

本轮产物：

- `results/research/motifgraphsid/audit_v82_pairwise_ranking_evidence.py`
- `results/research/motifgraphsid/V82_PAIRWISE_RANKING_EVIDENCE.json`（sha256 `cad8dfd8c80437504d876c03f1ab1bcf3836a7abcca9b64351c41e7d1d8c61fa`）
- `results/research/motifgraphsid/V82_REPORT.md`

---

## 5. 执行与测试结果

- 配对脚本实际执行成功：`exit 0`（约 1.1s；10/10 pairs audited，missing 0）。
- 必须的 Stage4 MCP `stage4_validation_paired` v41 vs v38 实际调用成功：`exit 0`。
- 未建立新候选树，无候选树 TDD 测试；未启动正式 Stage2/Stage3 训练；未读取 parquet 标签。
- 提交前运行 `python3 tools/commit_guard.py`；最终 commit/gate 结果见当轮最终汇报。

---

## 6. Stage2 / Stage3 结果（本轮无新增正式训练）

- 当前最佳：**v41** — R@10 `0.106168`、R@5 `0.084733`、NDCG@10 `0.077928`、full hits `2630`。
- v3 基线：R@10 `0.1041095`、R@5 `0.0836428`、NDCG@10 `0.0759519`、full hits `2579`。
- v38：R@10 `0.104796`、NDCG@10 `0.078136`（最佳 NDCG@10）。
- `base_rq` R@10 `0.094663`；`beh_rq` R@10 `0.103585`。
- out-of-scope 对照：v54 `0.105482`、v72 `0.101001`、v75 `0.100840`（export rewrite invalid）。

---

## 7. 状态与下一步

- 起始 HEAD：`2dcba8b8a957a2b5609c01f652a8a3147e7b9a3c`。
- `.omp/motifgraphsid-loop-state.json` 将写入：`enabled=true`、`iteration=86`、`maxIterations=100`、`status="continue"`、`pendingContinuation=false`、`lastCommit`/`lastResultCommit` 本轮 SHA、`lastResult` v82 配对比较摘要、`decision`（无 rank-consistent held-out 改善；v41 仍 in-scope 最佳；不启动重复正式训练）。
- `nextHypothesis`（第 87 轮）：**v83 diagnostic/spec** — in-scope top ranking-only 候选树（v41/v38/v40/v44/v48/v70）的**源码级边界与 stop-gradient 审计**：检查候选树中双曲距离/排序损失只进入 motif-fusion next-item ranking/teacher 路径；验证 RQ-VAE readout 仍为纯 Huber、quantization 为 Euclidean、Sinkhorn 配置不变、target export 无 exp/log/tangent 投影后处理；同时核对各候选树专属测试对 stop-gradient/forward-backward 边界的覆盖并整理成可复算 JSON 证据与规格摘要。仍不启动正式训练，保持 `status="continue"` 直到第 100 轮。
