## 验收清单冻结(#918 第一段)

- Issue body sha256: `543e45e61220661c23d647a489e387a6921ae178e6fc97b1d1520fc4fa27b415`。
- `INFRA_MODE = FROZEN`;只做白盒诊断、v31 实现、单测与 smoke,**严禁 Stage2/SID/Stage3/Stage4**。
- 复制起点 `graphcoord/TIGER_2018_graphwedge_rq`;`model/*.py` 必须逐字节一致。
- 对比目标:#579 `results/research/issue579/graphwedge_riccisigned_v3_coords.npz`;
  v28 目标 `results/research/issue900/graphwedge_geokernel_v28_coords.npz`。
- 硬约束:v28 核函数不变;纯流形 `c/g`;零曲率 `K≡1` 逐位;无模体分支/双核/`#604` 特化。
- C1 TARGET_DIFF;C2 v31 实现;C3 硬约束;C4 登记+目标差;C5 单测(含 CPU gloo world=4 + 单卡 CUDA smoke、变异 ≥5)。
