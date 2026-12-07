## Issue #820 完成（Part 1：机制实施 + 目标构建；未训练）

**结论：PASS。** 零手调 `K_geo v18` 公式迁移到有向 `graphffl`：冻结标定全正曲率使
`rho = 0 → alpha = 0, gate = 0`，核函数落在 v13 平衡分支；同一函数在另外四个冻结标定上
分别取 v11 包络 / v13 平衡 / v9 `tanh` 分支，五模体统一。

### 验收

| 项 | 结果 |
|---|---|
| C1 复制与校验 | 14 文件一致、仅 `graphcoord.py` + `train_rqvae.py` 修改、5 新增；`model/*.py` 4/4 逐字节一致；train/items/metadata/forward 哈希全部匹配契约 |
| C2 硬性数学 | 零曲率/零增益严格 `K≡1` 且 `build_target` 走 `GF.build_arrays` 逐位分支；`c→0`/`g→0+` 连续；全正/混合符号兼容；无模体分支/查表；有向不对称保留、去自环、未排序 CSR 保序赋权 |
| C3 目标与证据 | target sha `218fe7c1…`、digest `a5aab89c…`，valid **6,883**，71,310 有向边，135,128 重加权不对称项；`K ∈ [0.687285, 1.178928]`，mean `0.986989`，enhanced `50%` |
| 测试 | `61 passed`（`PYTEST.log`） |
| DDP smoke | `world_size=4` gloo，loss `30.431882567997853`，finite/nonzero |
| TDD red | #773 v9 无 `asymmetry`/`signed_local_gate`/`balanced_cap`（`RED_PROOF.log`） |

### `v18` vs `#773/#774`（v9 tanh，2,437 hits）同边对照

内联 v9 参考场与 #773 identity 的核统计 **逐位一致**（`max_abs_drift = 0.0`）。

| 量 | v18 | v9 #773 |
|---|---:|---:|
| min / q50 / max | 0.687285 / 1.000000 / 1.178928 | 0.820345 / 0.949840 / 1.195005 |
| mean / std | 0.986989 / 0.112093 | 0.965694 / 0.120229 |
| enhanced / damped | 50.00% / 50.00% | 41.06% / 58.94% |
| Pearson / Spearman | 0.964952 / **0.997316** | — |
| Procrustes v18 vs v9 | **0.058336** | — |
| Procrustes v18 vs Euclidean #498 | 0.997461 | — |

### 五模体统一一致性

| 模体 | 分支 | alpha | gate |
|---|---|---:|---:|
| graphwedge v11 #786 | asymmetric envelope | 1.0 | 0 |
| graphm4 v11 #788 | v13 balanced | 0 | 0 |
| graphm3 v13 #797 | v13 balanced | 0 | 0 |
| graphrecip v18 #818 | v9 tanh | 7.65e-8 | 1.0 |
| **graphffl v18 #820** | **v13 balanced** | **0** | **0** |

### 证据

- `results/research/issue820/`：`DIAGNOSIS.md`/`DIAGNOSIS.json`（五模体 + v9 对照）、`PROVENANCE.json`、
  `TARGET_COMPARE.json`、`MODULE_CHECKS.json`、`VERDICT.md`、`REPORT.md`
- 目标：`results/research/issue820/graphffl_geokernel_v18_coords.npz` + `identity.json` +
  candidate `target_identity.json`
- 公共 Infra `path:sha256` 前后一致（`INTEGRITY_BEFORE.sha256 == INTEGRITY_AFTER.sha256`）
- commit `c0a6a67a7a`

两条测试断言在首轮被修正：全正 score 恒等式 `atol 1e-12 → 1e-10`（生产 epsilon 造成实测
`3.04e-12` 偏差），以及新增未排序 CSR 保序回归测试时暴露/修正了 `apply_kernel` 的结构编辑顺序；
生产机制语义未改变（重建 target 的 sha/digest 与首版完全一致）。

**未运行** Stage2 / SID 准入 / Stage3 / Stage4 / R2（issue 明确禁止）。按 issue 要求关闭，
等待下一轮白盒审计后再授权实跑。
