# Issue #950 VERDICT — graphm3 K_geo v34 第一段

## 判定:**PASS**

1. **L2 诊断**:v33 与 v23 的 L2 码本均 256/256 全用,prefix2 collision `0.429651` vs `0.429752`,
   triple `0.073272` vs `0.079016`;差距是条件 `L2|L1 = 0.307381` vs `0.345032` → 缺直接监督。
2. **v34 实现**:`L = L_final + λ2·g·L_L2`,`λ2=0.02`(= `GRAPH_WEIGHT_MAX`),
   `g = identity["gain"] = 0.16092168717454267`,`L_L2` 作用于前两层累计量化嵌入。
3. **零曲率**:`g=0` 时门控项精确为 0,`loss + term` 与 loss 逐位相等;目标与冻结
   `graphm3.build_arrays` 逐位相等(含 `content_digest`)。
4. **梯度**:`∂(λ2·g·L_L2)/∂g = λ2·L_L2` 非零;L2 项梯度可回传到 readout。
5. **测试**:全量 **87 passed**;gloo world=4 `DDP_OK`;单卡 CUDA `CUDA_OK`。

| # | 要求 | 结果 |
|---|---|---|
| C1 | L2_DIAGNOSIS.md | 完成 |
| C2 | 复制/SHA/机制 diff/`model` 零 diff | 通过 |
| C3 | `g=0` 损失逐位 | 通过 |
| C4 | `g>0` 非零、梯度对 g 非零 | 通过 |
| C5 | 正定/有界/去自环/gradcheck/零权重/同度 | 通过 |
| C6 | 6 变异 | 全检出 |
| C7 | gloo + CUDA | 通过 |
| C8 | 容量守卫 | 通过 |
| C9 | 禁止项 | 未触碰 |

## 备注

v34 只动训练侧 L2 监督与损失接线,核形状与目标完全沿用 v33;判定线仍为 `S_single=1,902`。
