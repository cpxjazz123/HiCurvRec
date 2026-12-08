# Issue #937 VERDICT — graphm4 K_geo v32 第一段

## 判定:**PASS**

1. **白盒诊断**:v20 与 v31 使用同一标定(issue553,sha `b04467a7…`)、同一 curvature/gain/sigmas;
   差异在核形状——v31 `abs=0.558828, norm=0.5, local=0.5`,振幅中位数标准化 + caps 压缩;
   v20 `abs=0, norm=0.5, local=1.0`,振幅 `tanh(z)`。目标 Procrustes `0.048501`、核 Pearson `0.953`。
2. **v32 实现**:严格登记 v20 形状;核统计与 v20 逐位相同;`g=0`/零曲率 `K≡1` 且与
   `graphm4.build_arrays` 逐位相等;正定有界、零对角、对称、CSR 顺序赋权、gradcheck、拓扑/零权重全过。
3. **对齐**:Procrustes(v32, v20) = **`0.004349` < 0.05**;v31 为 `0.048501`。剩余残差可归因于
   `graphcoord.py` 代际(v20 `6d8e8e0a…` vs 当前 `476cb946…`),不是核差异。
4. **测试**:28 机制+变异+守卫、66 全量、gloo world=4、单卡 CUDA 全通过。

| # | 要求 | 结果 |
|---|---|---|
| C1 | V20_VS_V31.md | 完成,含逐项数值 |
| C2 | 复制/SHA/机制 diff/`model` 零 diff | 通过(v20 helper 也逐字节一致) |
| C3 | v32 零曲率逐位 | 通过 |
| C4 | Procrustes <0.05 或解释 | **`0.004349` PASS** |
| C5 | 5+ 变异、gradcheck、拓扑 | 通过 |
| C6 | gloo world=4 + 单卡 CUDA | `DDP_OK` / `CUDA_OK` |
| C7 | 容量守卫 | 8 测试通过 |
| C8 | 禁止项 | 未触碰 |

## 根因

v28–v31 在 m4 上重新引入 `s_abs`、减半 `s_local`、并标准化/压缩振幅,caps 强度只是二阶现象;
继续调 p 不会恢复 v20。v32 恢复 v20 形状后核逐位一致。
