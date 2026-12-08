# Issue #947 CONTRACT — graphm3 v33 白盒对齐 v23(禁训)

- Issue: #947(body sha256 `5c6fabb2…`)
- INFRA_MODE: **FROZEN**;训练: **否**
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` → `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v33_rq`
- 机制:恢复 v23 在 m3 上的核形状(v20 shell + alpha-gated centering;m3 alpha=0 → 无 centering)
- 目标:Procrustes(v33, v23) < 0.05,否则解释不可达原因
- 硬禁止:双核、模体分支、`#604`、图曲率、`beh`;不得 Stage2/SID/Stage3/Stage4

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | V23_VS_V32_M3.md | 逐项 score/amplitude/标定对比 | 本目录 |
| C2 | 复制清单 + SHA + 机制 diff | `model/*.py` 4/4 逐字节 | `COPY_MANIFEST.json` |
| C3 | v33 实现 | 零曲率 `K≡1` 逐位 | 单测 |
| C4 | 目标构建 | Procrustes <0.05 或解释 | `BUILD_TARGET.log` |
| C5 | 单测 | 5+ 变异、gradcheck、拓扑 | `PYTEST_*.log` |
| C6 | gloo world=4 + CUDA smoke | 通过 | 日志 |
| C7 | 容量守卫 | 复用 | 测试 |
| C8 | 禁止项 | 未触碰 | 审计 |
