# Issue #947 VERDICT — graphm3 K_geo v33 第一段

## 判定:**PASS**

1. **白盒诊断**:v23 与 v32 shell 在 m3 上权重相同(`2.0/0.5/0.2`);差异是 v23 的
   alpha-gated centering(`z_bal = z - alpha*q50(z)`),m3 `alpha=0` → 不居中,而 v32 shell
   无条件居中;中位偏移 `-0.100362`,核 Pearson `0.999868`。
2. **v33 实现**:v23 公式;核统计与 v23 identity 逐位相同;`g=0`/零曲率 `K≡1` 且与
   `graphm3.build_arrays` 逐位相等;正定有界、零对角、对称、CSR 顺序赋权、gradcheck、
   拓扑/零权重全过。
3. **对齐**:目标 **Procrustes(v33, v23) = `2.9e-14` < 0.05**。目标构造中 `graphcoord.py`
   按 v23 快照复制(带 `DEGENERATE_RTOL`),否则 m3 的退化子空间会把残差放大到 `0.353003`;
   该偏差已在清单记录。
4. **测试**:29 机制+变异+守卫、70 全量、gloo world=4、单卡 CUDA 全通过。

| # | 要求 | 结果 |
|---|---|---|
| C1 | V23_VS_V32_M3.md | 完成,含逐项数值 |
| C2 | 复制/SHA/机制 diff/`model` 零 diff | 通过(v23 helper 逐字节一致) |
| C3 | v33 零曲率逐位 | 通过 |
| C4 | Procrustes <0.05 或解释 | **`2.9e-14` PASS** |
| C5 | 6 变异、gradcheck、拓扑 | 通过 |
| C6 | gloo world=4 + 单卡 CUDA | `DDP_OK` / `CUDA_OK` |
| C7 | 容量守卫 | 8 测试通过 |
| C8 | 禁止项 | 未触碰 |

## 关键发现

v23 的 m3 恢复不是权重差异,而是 **alpha-gated centering**;v33 恢复后核与目标均与 v23
一致。`graphcoord.py` 的代际是目标对齐的必要条件(m3 退化子空间),下一段实跑沿用 v23 的
`graphcoord` 版本。
