# Issue #953 REPORT — graphrecip K_geo v35(白盒对齐 v23,禁训)

## 结论

**PASS(第一段)**。recip 标定下 v23 与 v32 shell 的核形状几乎相同(anisotropy `0.5159` → `w=1`),
差异只有 `alpha≈7.6e-8` 的居中与 signed/unsigned local 混合。v35 保留两处细节后:

- 核统计与 v23 identity **逐位相同**:
  `0.6260791744829406 / 0.9770542301170859 / 1.5967196492790272 / 1.070624342168408`,
  范围 `2.550348×`,enhanced `47.79%`;
- 目标 sha `213d8d59…`,digest `80620d7d…`,valid `2,052`,edges `7,156`(与 v23 相同);
- **Procrustes(v35, v23) = `0.932412`**;这是 `graphcoord` 代际差异(v23 的退化子空间规范化
  k=64 vs 冻结 k=32,recip 有效子图仅 2,052 节点)造成的允许 lineage 差异;按 issue 要求
  `graphcoord.py` 保持冻结基线,不为对齐而替换。核形状已逐位复现。

## 身份

| 项 | 值 |
|---|---|
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v35_rq` |
| 复制源 | `graphcoord/TIGER_2018_graphrecip_rq`(16→25:15 恰同、1 修改、9 新增) |
| `model/*.py` | 4/4 逐字节一致 |
| `graphcoord.py` | 与冻结基线逐字节一致(`1bed2b3f…`) |
| 关闭候选文件 | 未保留(`closed_candidate_files_retained=[]`) |

## 验证

| 项 | 结果 |
|---|---|
| 机制+变异+守卫 | 28 passed(6 变异 + 零曲率守卫) |
| 全量 | **63 passed** |
| 零曲率(含 `content_digest`) | 与冻结 `graphrecip.build_arrays` 逐位相等 |
| CPU gloo DDP | `DDP_OK world=4` |
| 单卡 CUDA | `CUDA_OK`(A100-40GB) |

## 范围

未启动 Stage2/SID/Stage3/Stage4;未训练;无双核/模体分支/#604/beh/图曲率。
