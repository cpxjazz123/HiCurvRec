# Issue #947 REPORT — graphm3 K_geo v33(白盒对齐 v23,禁训)

## 结论

**PASS(第一段)**。m3 标定下 v23 与 v32 shell 的权重相同(`2.0/0.5/0.2`),差异只在
**alpha-gated centering**:m3 `alpha=0` 时 v23 不居中,而 v20/v32 shell 无条件减中位数。
v33 登记 v23 形状后:

- 核统计与 v23 identity **逐位相同**:`0.697489/0.990926/1.165267/0.981180`,范围 `1.670659×`;
- 目标 **Procrustes(v33, v23) = `2.9e-14` < 0.05**;
- 目标 sha `2ba339f3…`,digest `789fe5d7…`,valid 7,852,motif edges 146,894。

## 身份

| 项 | 值 |
|---|---|
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v33_rq` |
| 复制源 | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`(17→26:16 恰同、2 修改、9 新增) |
| `model/*.py` | 4/4 逐字节一致 |
| v23 helper | `curvdiff_m3.py`、`zero_diag.py` 与 v23 快照逐字节一致 |
| graphcoord | 按 v23 快照复制(`DEGENERATE_RTOL=0.01`),见 `COPY_MANIFEST.json` |

## 验证

| 项 | 结果 |
|---|---|
| 机制 + 变异 + 守卫 | **29 passed**(6 变异 + 零曲率守卫) |
| 全量 | **70 passed** |
| CPU gloo DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 单卡 CUDA | `CUDA_OK device=NVIDIA A100-SXM4-40GB loss=0.98926425` |

## 范围

未启动 Stage2/SID/Stage3/Stage4;未训练;无双核/模体分支/#604/beh/图曲率。
