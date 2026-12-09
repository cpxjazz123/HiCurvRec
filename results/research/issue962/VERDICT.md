# Issue #962 VERDICT

**PASS(第一段,禁训)**。

- v37 目标/核形状与 v23 参照 Procrustes **`6.344e-05` < 0.05**;核统计与 v23 逐位级一致;
- 零曲率 `g=0` 与冻结 `graphffl.build_arrays` 逐位相等(含 `content_digest`);
- 有向算子保留不对称(135,104 条非对称边)、零自环、存序赋权;
- 全量 55 passed、6/6 变异捕获、CPU gloo world=4、单卡 CUDA smoke、容量守卫 4 passed;
- 未启动任何 Stage2/SID/Stage3/Stage4。

#683 的 2,321 依赖训练期可学习混合,静态统一核不可达(已在 `FFL_SHAPE_DIAGNOSIS.md` §3 解释)。
第二段建议:单卡 1024×4 → global 4096 实跑 v37,判定线 `S_single = 2,079`;报告须标注单卡基线 span 283。
