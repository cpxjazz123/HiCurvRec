# Issue #929 VERDICT — K_geo v29 第一段

## 判定

**PASS。** caps 已改为 gain-adaptive:`cap_1=1+(2−1)/G_REF·g`、
`cap_2=1+(2.5−1)/G_REF·g`;wedge `g` 下复现 `2.0/2.5` 误差 `0.0`(要求 `<1e-6`),
m4 `g=0.116375` 下为 `1.287280/1.430920`。零曲率/零增益 `K≡1` 且与
`graphm4.build_arrays` 逐位相等;caps 随 g 单调、`g→0` 连续、有界、去自环、
gradcheck、零权重、同度、5 变异、容量守卫全部通过;CPU gloo `world=4` 与单卡 CUDA 通过。

| # | 要求 | 结果 |
|---|---|---|
| C1 | 复制/SHA/机制 diff/`model` 零 diff | 17→26:16 恰同、1 修改、9 新增;`model` 4/4 |
| C2 | v29 实现 + 目标构造 | 目标 sha `fbe0a71c…`,valid 9,754 |
| C3 | 零曲率逐位 = `graphm4.build_arrays` | 六数组逐位相等 |
| C4 | wedge 复现 `<1e-6` | `2.0/2.5`,误差 `0.0` |
| C5 | caps 单调、`g→0` 连续 | 通过 |
| C6 | 正定有界、去自环、gradcheck、零权重、同度 | 通过 |
| C7 | 变异 ≥5 全检出 | 5/5 |
| C8 | 容量守卫 | 8 测试通过 |
| C9 | gloo world=4 + 单卡 CUDA | `DDP_OK world=4`;`CUDA_OK` |
| C10 | 报告 | g/caps/K/范围/K<1、wedge 复现、v28/v20 对比齐全 |
| C11 | 禁 Stage2/SID/Stage3/Stage4 | 未启动 |

## 关键数字

- m4 `g=0.116375` → caps `1.287280/1.430920`;K 范围 `1.3665×`
  (v28 `1.5794×`、v20 `1.2480×`),`K<1=0.5`。
- wedge `g=0.405094` → caps `2.0/2.5`(v28 复现)。
