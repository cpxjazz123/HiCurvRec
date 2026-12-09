## #962 完成:graphffl v37 机制实施(禁训)

- 从冻结 `graphcoord/TIGER_2018_graphffl_rq` 逐文件复制;`model/*.py`、`graphffl.py`、`graphcoord.py`
  逐字节一致;未从 #683/v23/任何已关闭候选复制文件。
- 形状:v23 有向核(tag 有向 FFL 边按曲率核重加权,保留 CSR 存序与不对称,再 `D^-1/2` + `S+0.5S²` + SVD32)。
  - target sha `f118c2265b566c81…`,valid/edges `6,883 / 71,310`,非对称边 `135,104`;
  - 核 min/q50/max `0.820345 / 0.949840 / 1.195005`,mean `0.965694`,enhanced `0.410630`;
  - **Procrustes vs v23 `6.344e-05`(< 0.05)**;vs 冻结 #498 `1.326`(设计使然);vs #683 嵌入 `0.995`。
- #683 的 2,321 来自训练期可学习 `alpha,c` 混合,无静态目标可对齐;统一解析核不可复刻,详见
  `FFL_SHAPE_DIAGNOSIS.md` §3。v23 同 target 在 v9 为 2,437、#848 为 2,292,差异为运行方差。
- 零曲率 `g=0` 与冻结 `graphffl.build_arrays` 逐位相等(含 `content_digest`)。
- 验证:全量 **55 passed**、6/6 变异捕获、CPU gloo `world=4`、单卡 CUDA `CUDA_OK`、容量守卫 4 passed。
- **未启动 Stage2/SID/Stage3/Stage4**。建议第二段单卡 global 4096 实跑,判定线 `S_single = 2,079`,
  报告中标注单卡基线 span 283。
