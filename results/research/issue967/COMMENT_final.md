## #967 完成:graphffl v38 机制实施(禁训)

- 从冻结 `graphcoord/TIGER_2018_graphffl_rq` 逐文件复制(16 源 + 8 新增);`model/*.py`、`graphffl.py`、
  `graphcoord.py` 逐字节一致;未从 v37/#683/v23/_archive/任何已关闭候选复制文件(v37 仅只读参考)。
- 目标:v37 同形有向核,gain 固定 `0.19803038547465807`;target sha `f118c2265b566c81…`
  (= v37),valid/edges/asym `6883 / 71310 / 135104`;
  **Procrustes vs v37 `1.463e-15`(raw 最大差 0.0)**,
  **vs v23 `6.344e-05`(≤ 6.344e-05)**;
  核 min/q50/max `0.820345/0.949840/1.195005`,mean `0.965694`,
  `K<1` 占比 `0.589370`。
- 门控 L2:`quantized_prefix(levels=2)` + `l2_gated_loss`,`λ2=0.02`,`g=0.19803038547465807`(固定,不学习),
  有效权重 `0.003960607709493`;`g=0` 分支与计算图断开、总损失梯度逐位中性;`g>0` 时 encoder/head 梯度非零。
- 零曲率 `g=0` 与冻结 `graphffl.build_arrays` 逐位相等(含 `content_digest`)。
- 验证:全量 **61 passed**、8/8 变异、CPU gloo `world=4`、单卡 CUDA `CUDA_OK`、容量守卫 3 passed。
- 未启动 Stage2/SID/Stage3/Stage4。建议第二段单卡 global 4096,判定线 `S_single=2,079`
  (baseline `2,049`,span 283)。证据:`results/research/issue967/`。关闭 #967。
