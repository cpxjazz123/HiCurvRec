## #830 Part 1 完成（诊断 + v21 合法前沿，禁训）

**判决：NO_LEGAL_IMPROVEMENT。** v21 = v20 公式在楔形校准上的合法前沿（`w=0`、`alpha=1`、仿射包络）。

### 定量证据

| 对 | Procrustes | 谱（有效秩） | 核权 min/mean/max |
|---|---|---|---|
| v21 vs v11 | **0.04347** | 27.083 / 27.098 | 0.16064 / 0.67142 / 1.16065 vs 0.16064 / 0.67124 / 1.16742 |
| v21 vs #579 | **0.50695** | 27.083 / 27.065 | 0.16064 / 0.67142 / 1.16065 vs 0.16064 / 0.67189 / 1.22705 |
| v11 vs #579 | **0.50713** | 27.098 / 27.065 | — |

- 合法变体全部增大 vs #579 残差：幅度 product 0.953、blend50 0.578、sum 0.607、tanh 0.793；分数切换 w=0.25/0.5/0.75/1.0 → 0.594/0.677/0.791/0.853。
- #579 的 41 命中优势全在 L3 细结构（L3|L2 0.7057 vs 0.6925），来自被禁的 `K_- * K_+` 边级分配；边际分布与谱几乎一致，符号/分数/幅度都无法桥接 0.507。
- 五模体隔离：v21 与 v20 常量逐项相同，m3/m4/ffl（`alpha=0`）与 recip（`alpha=7.6e-8`）逐位复现 v20 目标，残差 0.0 < 0.05。

### 交付物（`results/research/issue830/`）

- `DIAGNOSIS.md` / `DIAGNOSIS.json`、`HYPOTHESES.json`、`WEDGE_PROBE.json`、`PROBE_B/C.log`、`TARGET_COMPARE.json`
- 目标：`graphwedge_geokernel_v21_coords.npz` sha `e867f776…`，identity/target_identity 自洽
- `PYTEST_FULL.log`：**54 passed**；`DDP_SMOKE.log`：4-rank gloo PASS；`RED_PROOF.log`：变异被测试抓住
- 候选树：`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v21_rq/`（`model/*.py` 与源树零 diff）

按 issue 的 fallback 条款，本轮回合给出负结论的定量证据并关闭；未启动任何 Stage2/3/4 训练。
