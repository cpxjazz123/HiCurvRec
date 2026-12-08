# Issue #953 VERDICT — graphrecip K_geo v35 第一段

## 判定:**PASS**

1. **白盒诊断**:recip 标定 `w=1`,v23 与 v32 shell 权重 `0/0.5/1.0`、amplitude `tanh(z)`;
   唯一差异是 `alpha≈7.6e-8` 的 alpha-gated centering 与 signed/unsigned local 混合。
2. **v35 实现**:独立实现混合曲率距离(新 `curvdiff_recip.py`)与零对角目标构建(新 `zero_diag.py`),
   未从 v23/任何已关闭候选复制文件;`graphcoord.py`/`model/*.py` 与冻结基线逐字节一致。
3. **核对齐**:K min/q50/max/mean 与 v23 identity **逐位相同**;valid `2,052`、edges `7,156` 相同。
4. **目标差异**:Procrustes(v35, v23)=`0.932412`,由 `graphcoord` 代际(v23 k=64 退化子空间规范化
   vs 冻结 k=32)造成;按 issue 要求不改 graphcoord,**解释为允许的 lineage 差异**(<0.05 不可达)。
5. **零曲率**:`g=0`/零曲率 → `K≡1`,目标与冻结 `graphrecip.build_arrays` 逐位相等(含 `content_digest`)。
6. **测试**:28 机制+变异+守卫、63 全量、gloo world=4、单卡 CUDA 全通过。

| # | 要求 | 结果 |
|---|---|---|
| C1 | V23_VS_V32_RECIP.md | 完成 |
| C2 | 复制/SHA/机制 diff/model 零 diff | 通过 |
| C3 | 零曲率含 digest 逐位 | 通过 |
| C4 | Procrustes <0.05 或解释 | 不可达,已解释(graphcoord 代际) |
| C5 | 5+ 变异、gradcheck、拓扑、零权重 | 通过 |
| C6 | gloo + CUDA | 通过 |
| C7 | 容量守卫 | 通过 |
| C8 | 禁止项(含 v23 复制) | 未触碰 |

## 备注

判定线 `S_single=2,122`;四卡基线 `2,234.33`、v23 `2,289`、`#729 2,282`、`#500 2,132` 只披露。
