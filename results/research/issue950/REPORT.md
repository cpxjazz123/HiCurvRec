# Issue #950 REPORT — graphm3 K_geo v34(曲率门控 L2 残差监督,禁训)

## 结论

**PASS(第一段)**。L2 诊断表明缺口不是码本容量/分配,而是 L2 累计嵌入缺少直接监督;
v34 在 v33 核形状上增加 `L = L_final + λ2·g·L_L2`:

- `λ2 = 0.02`(= 冻结 `GRAPH_WEIGHT_MAX`,可推导、不按 test 调);
- `g = target identity["gain"] = 0.16092168717454267`;
- `L_L2 = graph_coordinate_loss(head, quantized_L2, target)`,L2 为前两层的累计量化嵌入;
- `g=0` → 门控项精确为 0,损失与冻结基线逐位一致。

## L2 诊断(摘要)

| 项 | v33 | v23(四卡,披露) |
|---|---|---|
| L2 码字占用 | `256/256`,top1 `3.19%` | `256/256` |
| prefix2 collision | `0.429651` | `0.429752` |
| triple collision | `0.073272` | `0.079016` |
| **条件 L2\|L1** | **`0.307381`** | **`0.345032`** |

容量/分配与 v23 相当甚至更好;差距在 L2|L1,支持“L2 缺直接监督”的判断(`L2_DIAGNOSIS.md`)。

## 身份

| 项 | 值 |
|---|---|
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v34_rq` |
| 复制源 | `graphcoord/TIGER_2018_graphm3_rq`(17→29:16 恰同、1 修改、12 新增) |
| `model/*.py` | 4/4 逐字节一致 |
| `graphcoord.py` | 与冻结基线逐字节一致(`f29fb0be…`) |
| 目标 | sha `3aab7c28…`,digest `b92e47a6…`,valid 7,852,edges 146,894(与 v33 相同) |

## 验证

| 项 | 结果 |
|---|---|
| 机制+变异+centering+L2+守卫 | 累计用例全通过(`PYTEST_KERNEL.log`) |
| 全量 | **87 passed** |
| `g=0` 损失 | 门控项精确 0,`loss + term` 与 loss 逐位相等 |
| `g` 梯度 | `∂(λ2·g·L_L2)/∂g = λ2·L_L2 ≠ 0` |
| CPU gloo DDP | `DDP_OK world=4` |
| 单卡 CUDA | `CUDA_OK`(A100-40GB) |

## 范围

未启动 Stage2/SID/Stage3/Stage4;未训练;无双核/模体分支/#604/beh/图曲率。
