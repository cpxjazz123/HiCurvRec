# MotifGraphSID v84 诊断：全部 43 个 in-scope ranking-only 历史臂的源码边界与 target-export 审计

状态：**diagnostic-only；未启动正式 Stage2/Stage3 训练；未读取 `train/valid/test.parquet` 标签。**
轮次：88/100（双曲限定 next-item ranking 的新 prompt）。
输出：

- 脚本：`results/research/motifgraphsid/audit_v84_full_source_boundary.py`
- JSON：`results/research/motifgraphsid/V84_FULL_SOURCE_BOUNDARY_AUDIT.json`
  - sha256：`7ff867436a1104eceb426b27d1ec9c21b9746b3e81037b6d7dc6939929b54b55`
- V80 分类更正：`results/research/motifgraphsid/V80_SCOPE_CORRECTION.json`
  - sha256：`d3d13b6c87346d664d3a1025d88b21801ebd7b5a96931345d24395489308479d`
- 本报告：`results/research/motifgraphsid/V84_REPORT.md`

---

## 1. 上一轮复核与起始状态

- 起始 HEAD：`470193a7e983f58487f9731943a974040b8c3c6a`，工作区干净。
- 起始 `.omp/motifgraphsid-loop-state.json`：`iteration=88`、`maxIterations=100`、`status=continue`、`pendingContinuation=false`。
- 上轮 v83 已审计 v3 + 6 个 top in-scope ranking-only 候选（v38/v40/v41/v44/v48/v70）：violations `0`；所有候选树 22/22 文件与 run snapshot 匹配；14 个框架/边界文件与 v3 逐字节一致；readout 为纯 Huber、distance 为 Euclidean、训练常量与 v3 一致；builder 导出 raw fused unit coords；测试覆盖 readout/STE/Huber/stop-gradient 边界。
- 本轮将源码边界审计扩展到全部 **43 个** V80 `ranking_only` 历史臂及其 `build_target_*.py`。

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

## 3. 全量 43 臂源码边界审计结果

### 3.1 全局结果

- 审计臂数：**43**；全部候选树与 `build_target_<version>.py` 均存在。
- **framework_violations = 0**：所有 43 臂的 14 个边界/框架文件与 v3 一致、`structure_distillation_loss` AST/无 hyperbolic 标识符一致、`distances/distance.py` 为 Euclidean、trainer constants 与 v3 一致、`structure_distillation_loss` 活跃调用仅 3 处、无 hyperbolic readout/quantization 调用、target loader 无 forbidden transform calls。
- **snapshot_issues = 0**：所有 43 臂 `checked=True`、`all_match=True`（候选树文件与 frozen run snapshot `src` 一致）。
- **target-export violations = 5 arms**：之前 V80 归为 `ranking_only` 的 5 个臂在活跃 target export 路径中执行了切线 canonicalization 后处理；其余 **38 arms strict clean**。
  - 原 V80 `ranking_only` 43 臂中 5 个被撤销为 out-of-scope target post-processing；
  - 其余 38 臂严格保持 hyperbolic 仅在 next-item ranking，RQ-VAE readout/quantization/target export 原样。

### 3.2 被撤销的 5 个臂（活跃 target canonicalization）

| version | Stage3 R@10 | 活跃训练入口 / 位置 | target canonicalization 证据 | savez line |
|---|---:|---|---|---:|
| **v7_hyperbolic** | .096601 | `motifgraphsid.py::train_hyperbolic_residual` lines 532–711 | line 626: `projected, canonical_tangent_scale = canonicalize_tangent_coordinates(projected_raw, mask)`；函数返回 `projected` line 711，随后 builder 导出该坐标 | 170 |
| **v12_hyperbolic** | .098619 | builder line 121 `M.train_hyperbolic_radial` | `build_target_v12_hyperbolic.py` line 147: `coords, canonical_info = M.canonicalize_tangent_coords(coords, base_valid, target_mean_norm=1.0)` | 177 |
| **v13_hyperbolic** | .096238 | builder line 121 `M.train_hyperbolic_candidate_radial` | `build_target_v13_hyperbolic.py` line 147 同一 `canonicalize_tangent_coords` 调用 | 177 |
| **v14_hyperbolic** | .095551 | builder line 121 `M.train_hyperbolic_disentangled` | `build_target_v14_hyperbolic.py` line 147 同一调用 | 177 |
| **v17_hyperbolic** | .096036 | builder line 121 `M.train_hyperbolic_additive_disentangled` | `build_target_v17_hyperbolic.py` line 147 同一调用 | 178 |

说明：
- v7 的 canonicalization 位于 active ranking function 内部，builder 本身只取返回的 `coords`；v12/v13/v14/v17 在 builder 中显式 canonicalize 后写入 `coords` 并 `np.savez`。
- 这些臂的旧版 target 是通过双曲 ranking 训练后再对返回切线坐标做 `canonicalize_tangent_coord( s )` 尺度变换；按新 prompt 的“禁止用双曲坐标/切空间向量监督或改写 RQ-VAE、禁止用切空间投影构造 SID/量化 target”要求，归为 out-of-scope target post-processing，不再视为严格 in-scope ranking_only。
- 5 臂 Stage3 R@10 均 `.09555–.09862`，远低于 v41 `.106168`；不影响最佳臂结论。

### 3.3 其余 38 个 strict-clean ranking_only 臂

列表：
`v6, v8, v9, v10, v11, v15, v16, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v47, v48, v70`（均 `hyperbolic` 版本）。

注意：
- v6、v8–v20 的 builder 中出现的 `expmap0/logmap0/hyperbolic_distance_matrix` 调用全部位于 `np.savez` **之后**的 validation geometry 诊断统计中，不是 target export 路径；这些臂的 active export 仍是 raw 坐标（多数为 `np.asarray(coords)` 后 `np.savez`）。
- v22 导出 `radial.detach().cpu().numpy()`、v24 导出 `tangent.detach().cpu().numpy()` 属于 ranking 学习到的 raw 坐标直接导出，无后处理变换。
- 38 个 strict-clean 臂中包括 V83 已深审计的 top 6（v38/v40/v41/v44/v48/v70）；v41 仍是 strict-clean in-scope 最佳（R@10 `.106168`）。
- 测试覆盖方面：19 个较早臂缺少 `stop_gradient_prototype_detach` 测试（这些臂早于 stop-gradient prototype 机制）；top 6（v38/v40/v41/v44/v48/v70）在 V83 均已确认具备 readout/STE/Huber/disabled/stop-gradient/detach 测试及各自 mechanism-specific tests。

### 3.4 V80 scope correction

由于发现 5 个旧 `ranking_only` 臂实际含活跃 target canonicalization，本轮生成 `V80_SCOPE_CORRECTION.json`（不改写原 V80 JSON）：

- 原 V80 counts：`ranking_only=43`, `baseline_euclidean=3`, `readout_hyperbolic=12`, `target_transform_hyperbolic=2`, `quantization_hyperbolic=1`；
- 更正后 counts：
  - `ranking_only=38`
  - `baseline_euclidean=3`
  - `readout_hyperbolic=12`
  - **`target_transform_hyperbolic=7`**（原 v72/v74 + 撤销的 v7/v12/v13/v14/v17）
  - `quantization_hyperbolic=1`
- 撤销臂：`v7, v12, v13, v14, v17`；均保留原结果不改写；Stage3 结果均低于 v41。

---

## 4. 双曲假设与机制规格

本轮为全量源码边界审计，不新建候选、不启动正式训练。当前 strict-clean in-scope 机制边界保持不变：

- 允许双曲几何只进入 motif-fusion next-item ranking：
  $$s_{ij}=-d_{\mathbb H,c=1}(z_i^{fused},\operatorname{detach}(z_j^{prototype})),\quad
  d_{\mathbb H,c=1}(u,v)=2\operatorname{asinh}\sqrt{\sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)+\frac12\sinh\|u\|\sinh\|v\|(1-\cos\angle(u,v))+\varepsilon^2},\ \varepsilon=10^{-6}.$$
- RQ-VAE 侧保持 v3：
  $$\mathcal L_{struct}=0.05\,\operatorname{Huber}_{\delta=1}(\operatorname{head}(q),t),\quad q=q_1+q_2+q_3;$$
  raw fused unit target；Euclidean squared quantization；L1/L2 argmin、L3 Sinkhorn (`epsilon=0.003`, `iters=50`, `center_distance`) 不变。
- 禁止：双曲 readout/residual loss、双曲 quantization cost、exp/log/tangent/canonicalize target 后处理、双曲直接改写 SID collision/entropy 目标。

Stage2/Stage3 参考结果（无新增正式训练）：
- **v41**：R@10 `0.106168`、R@5 `0.084733`、NDCG@10 `0.077928`、full hits `2630`；
- v3：R@10 `0.1041095`、R@5 `0.0836428`、NDCG@10 `0.0759519`、full hits `2579`；
- v38：R@10 `0.104796`、NDCG@10 `0.078136`；
- `base_rq` R@10 `0.094663`；`beh_rq` R@10 `0.103585`；
- out-of-scope 对照：v54 `0.105482`、v72 `0.101001`、v75 `0.100840`（export rewrite invalid）。

---

## 5. 执行与测试结果

- v84 全量源码审计脚本实际执行成功：`exit 0`（约 7.9s；43/43 arms；framework_violations `0`；target_export_violations `5`；snapshot_issues `0`）。
- 必须的 Stage4 MCP `stage4_collect` v41 vs v3 调用成功：`exit 0`，bundle sha256 `abd88d1e263fad74abbb4f343869ed90b50f67944232e6fa189852be2b29fc5d`。
- 未启动正式 Stage2/Stage3 训练；未读取 parquet 标签；未执行候选树 pytest（本轮为 AST/源码/快照/测试名静态审计）。
- 提交前运行 `python3 tools/commit_guard.py`；最终 commit 与推送 gate 结果见当轮最终汇报。

---

## 6. 状态与下一步

- 起始 HEAD：`470193a7e983f58487f9731943a974040b8c3c6a`；本轮新增脚本、V84 JSON、V80_SCOPE_CORRECTION JSON、报告。
- `.omp/motifgraphsid-loop-state.json` 将写入：`enabled=true`、`iteration=88`、`maxIterations=100`、`status="continue"`、`pendingContinuation=false`、`lastCommit`/`lastResultCommit` 本轮 SHA、`lastResult` v84 全量源码边界审计摘要、`decision`（38 strict-clean ranking_only；撤销 5 个 canonicalization 越界臂；V80 correction 更新；v41 仍最佳；不启动重复正式训练）。
- `nextHypothesis`（第 89 轮）：**v85 diagnostic** — 对 top strict-clean in-scope 候选树（v38/v40/v41/v44/v48/v70，v3 参照）执行**聚焦边界测试**：仅运行 readout Huber/STE backward/disabled/empty-mask 与 stop-gradient/detach 相关测试（不做正式训练、不跑全量 benchmark），验证源码静态审计对应的测试在当前环境实际通过；记录每棵树 passed/failed 与耗时，调用 Stage4 MCP，输出 V85 JSON/report；保持 `status="continue"` 直到第 100 轮。
