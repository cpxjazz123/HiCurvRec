## Issue #823 完成（Part 1：诊断 + 机制；禁训）——**负结果：低端修复不可强化**

**v19 已实现、目标已构建、测试/冒烟全绿；四个冻结模体保真通过，但 `graphffl` 的
“显著降低 vs #774”目标未达成。**

### 关键测量

| 模体 | v19 Procrustes vs 参考 | 阈值 |
|---|---:|---:|
| graphwedge vs v11 #786 | **0.0435** | <0.05 PASS |
| graphm3 vs v13 #797 | **0.0116** | <0.05 PASS |
| graphm4 vs v11 #788 | **0.0408** | <0.05 PASS |
| graphrecip vs v18 #818 | **0.0000** | <0.05 PASS |
| graphffl vs v9 #774 | **0.053785**（v18 0.058336） | “显著” **NOT MET** |

`graphffl` 核：`K ∈ [0.697663, 1.182076]`（v18 `[0.687285, 1.178928]`，v9 `[0.820345, 1.195005]`）；
`K_min` 偏差 v18 `0.1331` → v19 `0.1227`；field Pearson `0.971738`、Spearman `0.997316`。

### 机制

`v19 = v18` 公式 + 平衡分支按**无参曲率各向异性**混合 v9 `tanh`：
`beta = clip((std(|c|)/mean(|c|))², 0, 1)`，`f_blend = (1−beta)·f_bal + beta·tanh(z)`；
FFL `beta=0.0847`，m3 `0.0237`，m4 `0.624`。无模体分支、无查表、无新增拟合常数。

### 设计搜索（三组预注册探针，`PROBE*.json`）

| 方案族 | m3 Procrustes | ffl vs v9 | 结论 |
|---|---:|---:|---|
| 非对称负端 cap（half/sqrt/pow25/unit） | **0.348** | 0.058–0.072 | m3 直接崩，ffl 不改善 |
| tanh 混合 β=g / β=a | **0.348** | 0.046–0.049 | ffl 略好但 m3 崩 |
| tanh 混合 β=g² | 0.0119 | 0.0561 | m3 安全、ffl 几乎不动 |
| **各向异性混合 β=a²（v19）** | **0.0116** | **0.0538** | **可行前沿** |
| 各向异性混合 β=a^1.5 | **0.348** | 0.0505 | m3 崩 |

**根因**：v18-vs-v9 的差距主要来自 **score 组成**
（`2.0·s_abs + 0.5·s_global + 0.2·s_local` vs v9 `0.5·s_global + 1.0·s_local`），不是
幅值 cap——把完整 v9 `tanh` 幅值放到 v18 score 上，FFL Procrustes 反而 `0.0672`。
且 m3 的 rank-32 目标对整体权重变化极敏感（核 Pearson `0.993` → Procrustes `0.348`），
任何足够强的统一修复都会破坏 m3；同时满足两者需要一条按 m3/FFL 曲率向量调出的
regime 转换，即 fitted transition，违反 issue 的“无参”约束。

### 交付与验证

- 目标：`graphffl_geokernel_v19_coords.npz` sha `871e05e7…`、digest `07fa9f9c…`，
  valid 6,883、71,310 有向边、135,160 不对称项；
- `62 passed`（`PYTEST.log`）；4 卡 gloo smoke loss `30.431882567997853`；TDD red proof on v18；
- 复制规范：14 文件一致、`graphcoord.py`+`train_rqvae.py` 修改、5 新增；`model/*.py` 4/4 逐字节一致；
- 公共 Infra `path:sha256` 前后一致；
- 证据 `results/research/issue823/`（`DIAGNOSIS.md/json`、`PROBE*.json`、`PROVENANCE.json`、`VERDICT.md`、`MODULE_CHECKS.json`）；commit `e1cb939a47`。

### 知识增量

H13 `REFUTED`（低端 cap/幅值修复无法在不破坏 m3 的前提下强化）；H14 `UNTESTED`（未授权 Stage3）。
下一轮应针对 **score 组成**（`s_abs`/`s_local` 权重）设计曲率 regime，而不是继续调幅值 cap。
