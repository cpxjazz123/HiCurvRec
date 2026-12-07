## Issue #827 完成（Part 1：graphm4 v20 实施 + 诊断；禁训）

**结论：PASS（健康但实质不同于 v11 的新目标）。** `K_geo v20` 公式原封不动移植到
`graphm4`（`a=0.789 → w=1`，即 v9 score + `tanh`），绑定冻结 #553 标定；目标结构/数值
全部健康，但并非 v11 的可替换复现（Procrustes `0.183`），是否提升召回需后续授权实跑。

### 测量

| 量 | v20 | v11 #788 | v5 #753 |
|---|---:|---:|---:|
| kernel min / max | **0.890155 / 1.110925** | 0.768711 / 1.052848 | 0.765273 / 1.060543 |
| kernel mean | **0.997690** | 0.946326 | 0.946915 |
| enhanced share | **46.02%** | 13.16% | 14.45% |
| effective rank (RANK=32) | **24.389** | 24.091 | — |
| Procrustes vs v20 | — | **0.183102** | **0.181329** |

- 场相关：v20 vs v11 Pearson `0.8169`、Spearman `0.8009`、max abs `0.1678`；
- 频谱：v20 top-5 `1.49400, 0.92370, 0.73358, 0.64359, 0.47166` vs v11
  `1.49403, 0.92917, 0.74074, 0.64654, 0.46919`（谱几乎保持，Procrustes 差异来自边重加权）；
- 目标：`graphm4_geokernel_v20_coords.npz` sha `7fbf2a33…`，valid `9,754`，motif edges `786,506`；
- #553 curvdiff 目标 Procrustes `0.341234`。

### 健康判定

有效、非坍缩：valid 9,754、满秩 32 频谱（有效秩 24.389 vs v11 24.091）、`K>0` 有界、
零对角对称（`(out-out.T).nnz=0`）、零曲率走 `GM4.build_arrays` 逐位分支、保序 CSR。
v20 把核中心移到 1 并收窄阻尼（enhanced 46% vs v11 13%），是一个新的 v9 分支目标；
不应作为 v11 的 drop-in。后续 Stage3 应作为独立机制对照 v5 `2,368` / v11 `2,340` /
#553 `2,313`。

### 交付与验证

- `57 passed`（`PYTEST.log`）；4 卡 gloo smoke loss `34.11130952963604`；TDD red proof on v11；
- 复制规范：14 文件一致、`graphcoord.py`+`train_rqvae.py` 修改、6 新增；`model/*.py` 4/4 逐字节一致；
- 公共 Infra `path:sha256` 前后一致；
- 证据 `results/research/issue827/`（`DIAGNOSIS.md/json`、`PROVENANCE.json`、`VERDICT.md`、`MODULE_CHECKS.json`）；commit `d63db08036`。

### 过程修正（透明记录）

首轮发现 m4 `graphcoord.py` 的 stable-SVD canonicalisation 未移植（单测捕获），已补上并
重建目标（sha `df89b2bb…` → `7fbf2a33…`，核统计不变）；零曲率 e2e 测试改用对称网格图
（`GM4.build_arrays` 要求对称邻接），并补 identity `valid` 字段。均为测试/接线修复，
机制未改。

### 知识增量

H17 `RESOLVED`（v20 m4 目标健康、非坍缩、有效秩不低于 v11）；H18 `UNTESTED`（未授权 Stage3）。
