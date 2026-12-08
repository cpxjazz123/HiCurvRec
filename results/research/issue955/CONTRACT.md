# Issue #955 CONTRACT — graphrecip v36: k=64 目标坐标系对齐(禁训)

- Issue: #955(body sha256 `0055e8b7…`)
- INFRA_MODE: **FROZEN**;训练: **否**
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` → `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v36_rq`
- 机制:v35 核形状 + **k=64 退化子空间规范化的目标坐标系**(复现 v23 目标)
- 零曲率参考改为 v23 k=64 目标;第二段必须先跑 k=64 欧氏基线
- 硬禁止:双核、模体分支、`#604`、图曲率、`beh`;不得 Stage2/SID/Stage3/Stage4

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | RECIP_K32_VS_K64.md | 谱/坐标/有效秩/退化子空间/Procrustes 归因 | 本目录 |
| C2 | 复制清单 + SHA + 机制 diff | `model/*.py` 4/4 逐字节 | `COPY_MANIFEST.json` |
| C3 | 零曲率 k=64 逐位 | 含 `content_digest` | 单测 |
| C4 | 目标 vs v23 | Procrustes <0.05 或解释 | `BUILD_TARGET.log` |
| C5 | k=32/k=64 切换正确 | 通过 | 单测 |
| C6 | 5+ 变异、gradcheck、拓扑、零权重 | 通过 | `PYTEST_*.log` |
| C7 | gloo world=4 + CUDA smoke | 通过 | 日志 |
| C8 | 容量守卫 | 复用 | 测试 |
