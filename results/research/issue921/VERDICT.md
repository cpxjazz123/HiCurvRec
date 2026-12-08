# Issue #921 VERDICT — K_geo v33 第一段

## 判定

**PASS。** RMS 归一化有符号指数核已实现;动态范围 `5.465×`,达到建议阈值 `≥3.0×`
并超过 v28 的 `4.079×`;零曲率/零增益 `K≡1` 且与欧氏 `build_arrays` 逐位相等;
正定有界、零对角、对称、gradcheck、零权重、同度拓扑、5 个变异全部覆盖;
CPU gloo `world=4` 与单卡 CUDA smoke 通过。目标构造沿用 #918 未改。

## 验收对账

| # | 要求 | 结果 |
|---|---|---|
| C1 | 复制/SHA/机制 diff/`model` 零改动 | 16→23:15 恰同、1 修改、7 新增;`model` 4/4 逐字节一致 |
| C2 | v33 实现 + 目标构造 | `geokernel_v33_wedge.py`;目标 sha `a91aca5c…`,valid 9,913 |
| C3 | 零曲率 `K≡1` + 欧氏逐位 | 精确 ones;`build_target` 与 `GW.build_arrays` 六数组逐位相等 |
| C4 | 正/负/混合、有界、去自环、gradcheck、零权重、同度 | 全过 |
| C5 | 变异 ≥5 全检出 | 5/5 |
| C6 | gloo world=4 + 单卡 CUDA | `DDP_OK world=4`;`CUDA_OK` A100 |
| C7 | `RMS(S)`/`Ŝ`/`K`/动态范围/`K<1`/`K>1`/`g_prior` 依据 | 全部写入 `MEASUREMENT.json`/`REPORT.md` |
| C8 | 动态范围 ≥3.0× | `5.465×` |
| C9 | 禁 Stage2/SID/Stage3/Stage4 | 未启动 |

## 遗留(如实记录)

`K<1` 边为 0:冻结曲率配置下 `S` 全正,根因是负曲率块权重 `0.14184` < 正曲率
`0.85816`;RMS 归一化是正缩放,不能产生收缩边。未调参、未改 `w_j`。第二段是否
足以检验"有符号动态范围"假设,由白盒审计裁定。
