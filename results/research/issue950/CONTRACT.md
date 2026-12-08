# Issue #950 CONTRACT — graphm3 v34: 曲率门控 L2 残差监督(禁训)

- Issue: #950(body sha256 `1caebf30…`)
- INFRA_MODE: **FROZEN**;训练: **否**
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` → `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v34_rq`
- 机制:v33 核形状 + `L = L_final + λ2·g·L_L2`,`L_L2=graph_coordinate_loss(head, quantized_L2, target)`
- `λ2 = 0.02`(等于冻结 `GRAPH_WEIGHT_MAX`,可推导、不按 test 调);`g = target identity["gain"]`
- 零曲率:`g=0` → 门控项为 0,损失与冻结基线逐位一致
- 硬禁止:双核、模体分支、`#604`、图曲率、`beh`;不得 Stage2/SID/Stage3/Stage4

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | L2_DIAGNOSIS.md | v33 vs v23 的 L2 容量/分配/碰撞/残差/条件存活 | 本目录 |
| C2 | 复制清单 + SHA + 机制 diff | `model/*.py` 4/4 逐字节 | `COPY_MANIFEST.json` |
| C3 | `g=0` 损失逐位 | 与冻结基线一致 | 单测 |
| C4 | `g>0` L2 项非零、梯度对 g 非零 | 通过 | 单测 |
| C5 | 正定有界/去自环/gradcheck/零权重/同度 | 通过 | 单测 |
| C6 | 5+ 变异 | 全检出 | `test_v34_mutations.py` |
| C7 | gloo world=4 + CUDA smoke | 通过 | 日志 |
| C8 | 容量守卫 | 复用 | 测试 |
| C9 | 禁止项 | 未触碰 | 审计 |
