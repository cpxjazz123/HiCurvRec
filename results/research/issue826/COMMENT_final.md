## Issue #826 完成（Part 1：诊断 + 机制；禁训）——**ffl 修复达成，五模体合取不可行**

**score 组成假设在 ffl 上被证实：v20 的 ffl 目标与 #774 v9 目标逐位一致**
（sha `e2db5b28…`、digest `6ce3fe…`，Procrustes `0.0000`，`K_min 0.820345`）。
但同一单调各向异性门控会切换 m4，使其 Procrustes 达到 `0.1831`；按 issue 的回退条款，
五模体合取的不可能性已定量记录。

### v20 机制

`w = clip((a − 0.265)/0.02, 0, 1)`，`a = std(|c|)/mean(|c|)`；score 组成与平衡幅值从
v18（`w=0`）连续过渡到 v9 组成 + `tanh`（`w=1`）。各向异性：m3 `0.154`、wedge `0.251`、
ffl `0.291`、recip `0.516`、m4 `0.789`；门控值：m3/wedge `0`，ffl/recip/m4 `1`。

### 测量（`DIAGNOSIS.json`）

| 模体 | v20 Procrustes vs 参考 | 阈值 | 判定 |
|---|---:|---:|---|
| graphwedge vs v11 | 0.0435 | <0.05 | PASS |
| graphm3 vs v13 | 0.0081 | <0.05 | PASS |
| **graphm4 vs v11** | **0.1831** | <0.05 | **FAIL** |
| graphrecip vs v18 | 0.0000 | <0.05 | PASS |
| **graphffl vs v9** | **0.0000** | <0.03 | **PASS** |
| **graphffl K_min** | **0.820345** | >0.78 | **PASS** |

### 门控扫描与不可兼得边界（`PROBE.json`）

| 门控 | wedge | m3 | m4 | ffl vs v9 / K_min |
|---|---:|---:|---:|---|
| v18 | 0.0435 | 0.0081 | 0.0425 | 0.0583 / 0.6873 |
| lin `(a−0.16)/0.13` | 0.7857 | 0.0081 | 0.1831 | 0.0000 / 0.8203 |
| mid `(a−0.25)/0.05` | 0.1428 | 0.0081 | 0.1831 | 0.0145 / 0.7950 |
| **sharp `(a−0.265)/0.02`** | **0.0435** | **0.0081** | **0.1831** | **0.0000 / 0.8203** |

不可兼得论证：`a(m4)=0.789 > a(ffl)=0.291`，任何单调非降门控在 `w_ffl ≥ 0.82` 时必然
`w_m4 ≥ 0.82`，m4 实测 `0.1831`；wedge `a=0.251` 又要求 `w_wedge ≤ ~0.005`，因此门控必须在
`(0.251, 0.291)` 内跳变。要同时满足五模体只能使用围绕 `a≈0.291` 的非单调窗口，即 fitted
motif selector，违反“无模体分支/无拟合过渡”约束——这正是 issue 要求记录的帕累托边界。

### 交付与验证

- 目标 sha `e2db5b28…`（= v9），valid 6,883，71,310 有向边，135,118 不对称项；
- `57 passed`（`PYTEST.log`）；4 卡 gloo smoke loss `30.431882567997853`；TDD red proof on v19；
- 复制规范：14 文件一致、`graphcoord.py`+`train_rqvae.py` 修改、5 新增；`model/*.py` 4/4 逐字节一致；
- 公共 Infra `path:sha256` 前后一致；
- 证据 `results/research/issue826/`（`DIAGNOSIS.md/json`、`PROBE.json`、`PROVENANCE.json`、`VERDICT.md`、`MODULE_CHECKS.json`）；commit `eb34def6db`。

### 知识增量

H15 `REFUTED`（ffl 子命题已证实，但五模体合取在单调无拟合门控下不可行）；H16 `UNTESTED`。
下一轮需要 owner/审计决定：接受一个 fitted 窗口，还是为 m4 单独设定保真判据。
