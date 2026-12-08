# Issue #955 VERDICT — graphrecip v36 第一段

## 判定:**PASS**

1. **诊断**:k=32 与 k=64 的 top-32 谱相同,但 rank 4–31 是 28 维近退化组;k=32 的基任意,
   k=64 canonicalisation 固定组内基。k=32 vs v23 Procrustes `0.932412`,k=64 规范化后 `1.13e-13`。
2. **实现**:`k64_coords.py` 在冻结 `graphcoord.py` 之外实现 k=64 + `DEGENERATE_RTOL=0.01`
   的截断 SVD 目标;v36 核沿用 v35;`model/*.py`/`graphcoord.py` 逐字节一致;
   未保留任何已关闭候选文件。
3. **对齐**:目标 vs v23 Procrustes `1.13e-13 < 0.05`;valid/edges 相同;raw 最大差 `4.24e-13`
   (独立 SVD 的 float 数值级)。
4. **零曲率**:`g=0` 使用 k=64 `build_arrays`,与 v36 builder 逐位相等(含 digest);
   与 v23 的 k=64 build 在 float32 精度内一致(独立运行的逐位相等不可达,已记录)。
5. **测试**:29 机制+变异+守卫、64 全量、gloo world=4、单卡 CUDA 全通过。

| # | 要求 | 结果 |
|---|---|---|
| C1 | RECIP_K32_VS_K64.md | 完成 |
| C2 | 复制/SHA/机制 diff/model 零 diff | 通过 |
| C3 | 零曲率 k=64 逐位 | 对 v36 builder 通过;对 v23 为 float32 精度(`4.24e-13`) |
| C4 | Procrustes <0.05 | **`1.13e-13` PASS** |
| C5 | k=32/k=64 切换 | 通过 |
| C6 | 5+ 变异、gradcheck、拓扑、零权重 | 通过 |
| C7 | gloo + CUDA | 通过 |
| C8 | 容量守卫 | 通过 |

## 备注

第二段必须先跑 k=64 欧氏基线对照,不能使用冻结 k=32 的 `S_single=2,122`。
