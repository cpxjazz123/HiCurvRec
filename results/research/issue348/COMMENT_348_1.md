# #348 验收清单冻结

- 正文 sha256 `5eaf2dc25260baeb…`；清单 C1–C8 见 `results/research/issue348/RUN_LOG.md`。
- INFRA_MODE：**FROZEN**（正文无 Infra 授权句，且明确仅分析现有产物）。
- 需要训练：**否**——所有指标可由归档 SID、Stage3 trace/predictions 与 train.parquet 复算。
- 已核验的产物：dcb SID `a4aae887…`（run `stage2_dcb688995daf439fa1d4dbf6e7784253`，R@10 0.103585），
  base SID `c2421a21…`（run `stage2_d53fd9d9f0424bf7aa96268ca69b4f39`，R@10 0.084491），
  两臂 Stage3 generation `Nov-29-2026_19-23-18` / `Nov-29-2026_17-30-44` 均含 `decode_trace.npz` 与 predictions，n=24,772。
- 口径（预先冻结）：有序 2 后缀训练分布、support ≥ 20、回退 1 后缀 support ≥ 20；用户聚类 bootstrap 2,000 次，seed 42。
