# Issue #937 CONTRACT — graphm4 v32 白盒对齐 v20(禁训)

- Issue: #937(body sha256 `1ff728cf…`)
- INFRA_MODE: **FROZEN**;训练: **否**
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` → `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v32_rq`
- 机制:恢复 v20 的 m4 核形状(score 权重 `0/0.5/1.0`,amplitude `tanh(z)`,无 caps 压缩、无中位数标准化)
- 目标:Procrustes(v32, v20) < 0.05,否则解释不可达原因
- 硬禁止:双核 `K_-*K_+`、模体分支、`#604`、图曲率、`beh`;不得 Stage2/SID/Stage3/Stage4

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | V20_VS_V31.md | 逐项目标/核公式/标定对比 | 本目录 |
| C2 | 复制清单 + SHA + 机制 diff | `model/*.py` 4/4 逐字节 | `COPY_MANIFEST.json` |
| C3 | v32 实现 | 零曲率 `K≡1` 逐位 | 单测 |
| C4 | 目标构建 | Procrustes <0.05 或解释 | `BUILD_TARGET.log` |
| C5 | 单测 | 5+ 变异、gradcheck、拓扑 | `PYTEST_*.log` |
| C6 | gloo world=4 + CUDA smoke | 通过 | 日志 |
| C7 | 容量守卫 | 复用 | 测试 |
| C8 | 禁止项 | 未触碰 | 审计 |
