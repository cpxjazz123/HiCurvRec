# Issue #927 VERDICT — graphm4 v28 迁移 + 容量守卫

## 判定

**PASS。** graphm4 迁移树复用(#906/#909 已存在),v28 五个公式函数与归档 graphwedge v28
逐字节相同;`model/*.py` 4/4 一致;目标 issue906 存在且身份匹配(sha `61718b9f…`,
valid 9,754)。容量感知 L1 守卫已实现并通过回归:v28 wedge/v35 判 **OK**,
单码坍塌判 **COLLAPSE**。全量 **65 passed**,CPU gloo `world=4` 与单卡 CUDA 通过。

| # | 要求 | 结果 |
|---|---|---|
| C1 | 复制/SHA/机制 diff/`model` 零 diff | 源 17→28 文件:16 恰同、1 修改(train 接线)、11 新增;`model` 4/4 |
| C2 | 原样 v28 核 | 五个函数 AST 源码与归档 v28 逐字节相同 |
| C3 | 零曲率逐位 = `graphm4.build_arrays` | 预存测试通过 |
| C4 | 正定有界/去自环/gradcheck/零权重/同度 | 通过 |
| C5 | 变异 ≥5 全检出 | 5/5 |
| C6 | 守卫回归 | v28/v35 OK,单码 COLLAPSE |
| C7 | gloo world=4 + 单卡 CUDA | `DDP_OK world=4`;`CUDA_OK` |
| C8 | 报告 | K 分布、负组为空、守卫回归齐全 |
| C9 | 禁 Stage2/SID/Stage3/Stage4 | 未启动 |

## 备注

- 目标树为 #906/#909 既有实现,本次没有重建覆盖(避免破坏既有目标与 1,770 记录)。
- graphm4 标定全正曲率(`negative_mass=0`),负组为空是预期行为。
- #909 的 1,770 是 global=1024 口径,不可与四卡/单卡 4096 直接比较;第二段需按 4096 重跑。
