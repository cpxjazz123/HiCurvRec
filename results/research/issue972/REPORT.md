# Issue #972 REPORT — graphffl K_geo v40 对称化曲率目标(禁训)

## 实施

- 冻结 `graphcoord/TIGER_2018_graphffl_rq` → `TIGER_2018_graphffl_geokernel_v40_rq`;
  16 源文件复制,新增 `geokernel_v40_ffl.py`、`curvediff_v40.py`、构建/冒烟脚本与 3 个测试文件;
  **未从 v37/v38/v39/#683/v23/_archive/任何已关闭候选复制文件**;
- `model/*.py` 4/4、`graphffl.py`、`graphcoord.py`、`graphcoord_reference.py` 逐字节一致;
- 机制:有向 FFL 边按 v37 核重加权 → `A_k = out + out^T` → `D^-1/2` + `S+0.5S²` + SVD32。

## 目标与谱

| 项 | 值 |
|---|---|
| target sha / digest | `e7e75f94645c5cef…` / `2274886ff0b886db…` |
| valid / motif edges / asym | `7432 / 136034 / 0` |
| 核 min/q50/max/mean | `0.820345/0.949840/1.195005/0.965694` |
| **effective rank** | **`31.226868619`**(冻结 `31.100766251`;阈值 `>10`) |
| Procrustes vs 冻结 | `0.363138` |

## 验证

- 全量 **52 passed**;变异 **6/6** 检出;容量守卫 3 passed;
- `g=0` 与冻结 `graphffl.build_arrays` 逐位相等(含 `content_digest`);对称性 `(a_k-a_k^T).nnz==0`;
- CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100);
- 未启动 Stage2/SID/Stage3/Stage4。

## 关闭条件

实现 + 单测 + smoke 齐全;`g=0` 逐位等价;有效秩 `31.2269 > 10` 且已记录 → 满足。
建议签发第二段单卡 `global=4096` 实跑,判定线 `S_single=2,079`(baseline `2,049`,span 283)。
