## Issue #815 完成（Part 1：诊断 + 机制实现；未训练）

**结论：PASS。** `K_geo v18` 在 `graphrecip` 上恢复常数 `norm_weight = 0.5`，目标回到 `v9` 几何，
同时三参考模体保持冻结核。

### 证据（commit `7c4aff4745`）

| 验收项 | 结果 |
|---|---|
| `graphrecip` vs `v9` | Pearson `0.9999999999999998`，Spearman `0.9999999981`，RANK=32 Procrustes **`2.15e-8`** |
| `graphrecip` vs `v16` | Procrustes `0.00748`；vs `v17` `0.81933`（实质目标迁移） |
| `graphwedge` / `graphm3` / `graphm4` | Procrustes `0.04347` / `0.00814` / `0.04252`（全部 `< 0.05`） |
| 核分布（`graphrecip`） | `[0.626079, 1.596720]`，mean `1.070624`，enhanced `47.79%` |
| 复制规范 | 14 文件一致、仅 `graphcoord.py` + `train_rqvae.py` 修改，`model/*.py` 4/4 逐字节一致 |
| 单测 | `59 passed`（`PYTEST.log`） |
| DDP smoke | `world_size=4` gloo，loss `38.02877102900297`，finite/nonzero |
| TDD red proof | `v17` 的 `norm_weight_effective = 7.29e-9` 违反 v18 常数 0.5 规格 |

- 诊断：`results/research/issue815/DIAGNOSIS.md` / `DIAGNOSIS.json`
- 溯源：`PROVENANCE.json`（基线 `d2232b893e`，`source_matches_baseline=true`）
- 目标：`graphrecip_geokernel_v18_coords.npz` sha256 `76d36667…`（identity 已入库）
- 裁决：`VERDICT.md`（C1–C7 全 PASS；§6.4 五项检查通过）
- 假设：H6（恢复常数 0.5 复原 v9 目标）`RESOLVED`；H7（Stage3 恢复）`UNTESTED`

期间对两条测试断言的容差做了修正（`atol 1e-12 -> 1e-6`、Spearman `1e-9 -> 1e-7`），
依据是机制本身保留 `alpha = 7.65e-8`，偏差上界 `alpha·max|m| = 3.45e-7`（实测
`max|z−z_v9| = 4.83e-8`）；生产机制代码未改。

**未运行** Stage2 / SID 准入 / Stage3 / Stage4 / R2（issue 明确禁止）。公共 Infra
`path:sha256` 前后一致（`INTEGRITY_BEFORE.sha256` == `INTEGRITY_AFTER.sha256`）。

按 issue 要求关闭，等待下一轮白盒审计后再授权实跑。
