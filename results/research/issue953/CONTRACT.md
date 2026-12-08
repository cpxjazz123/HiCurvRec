# Issue #953 CONTRACT — graphrecip v35 白盒对齐 v23(禁训)

- Issue: #953(body sha256 `e7f24c9a…`)
- INFRA_MODE: **FROZEN**;训练: **否**
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` → `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v35_rq`
- 机制:v20 shell + alpha-gated centering,(recip 标定下 `w=1`,amplitude=`tanh(z)`,权重 `0/0.5/1.0`)
- `graphcoord.py` 保持冻结基线;**不从 v23/任何已关闭候选复制文件**
- 目标:Procrustes(v35, v23) <0.05,否则解释不可达原因
- 硬禁止:双核、模体分支、`#604`、图曲率、`beh`;不得 Stage2/SID/Stage3/Stage4

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | V23_VS_V32_RECIP.md | 逐项 score/amplitude/centering/caps/标定对比 | 本目录 |
| C2 | 复制清单 + SHA + 机制 diff | `model/*.py` 4/4 逐字节 | `COPY_MANIFEST.json` |
| C3 | 零曲率 `K≡1` 与冻结 `graphrecip.build_arrays` 逐位(含 digest) | 通过 | 单测 |
| C4 | 目标构建 | Procrustes <0.05 或解释 | `BUILD_TARGET.log` |
| C5 | 5+ 变异、gradcheck、拓扑、零权重 | 通过 | `PYTEST_*.log` |
| C6 | gloo world=4 + CUDA smoke | 通过 | 日志 |
| C7 | 容量守卫 | 复用 | 测试 |
| C8 | 禁止项(含 v23 复制) | 未触碰 | 审计 |
