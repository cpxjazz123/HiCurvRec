# Issue #830 REPORT

## 交付

1. **DIRECTORY**：`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v21_rq/`（来源 `graphcoord/TIGER_2018_graphwedge_rq`，`model/*.py` 零 diff）。
2. **TARGET**：`results/research/issue830/graphwedge_geokernel_v21_coords.npz`（sha `6ec370fd…`，valid 9913）与 `identity.json`、`target_identity.json`。
3. **DIAGNOSIS**：v21/v11/#579 的核权、RANK=32 谱、Procrustes；全部合法变体扫描（`DIAGNOSIS.md`/`DIAGNOSIS.json`）。
4. **TESTS**：`54 passed`（v21 树 tests；含零曲率 K≡1、c→0 连续、混合符号、去自环、同度拓扑、未排序 CSR、gradcheck、零权重、五模体）。
5. **DDP**：`world_size=4` gloo smoke PASS（finite/nonzero gradient）。
6. **RED**：`TRANSITION_LOW=0.24` 变异被冻结 regime 测试抓住（`assert 0.54897 == 0.0`）。

## 结论

**没有合法纯流形改进能缩小 vs #579 的残差**：#579 的 Procrustes 距离 0.507 与 v11/v21 的边际核权、谱几乎一致，
差异是 `K_- * K_+` 的边级重分配（被禁）。v21 是合法前沿；此负结论为下一轮白盒审计提供定量边界。
