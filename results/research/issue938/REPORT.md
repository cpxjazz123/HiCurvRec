# Issue #938 REPORT — graphm4 K_geo v32 第二段(单卡 Stage2/3/4)

## 结论

**1,984 / 24,772 hits(`test_R@10 = 0.0800904`),`BELOW_V20`。**
按 issue 判定:`< 2,372` → **负结果:迁移复现失败,需继续诊断**。守卫 OK,计入机制判定。
v32 相对 v28/v29/v31 分别 +160/+44/+59,但仍比 v20 低 388、比 baseline 低 322。

## 身份

| 项 | 值 |
|---|---|
| Stage2 run | `stage2_15cb12f8347b4a279aa13584bea20e4d` |
| SID sha256 | `04c3b3ff789dff9e44953215b905a0e105524967da5511cbedec503e68123def` |
| Stage3 generation | `Dec-08-2026_22-49-27` |
| checkpoint sha256 | `a9d73e55cb11c53d982708d4c024e1950eb2cf2156a917dd8a4f3a12d8ad750d` |
| Stage4 | **PASS**,`archive_ready=true`,`issues=[]` |
| R2 | **`r2:genrec/454/`**(57 files) |
| 机制 SHA | `be3c56b6f99b`(核心机制零改动) |

## 单卡口径

`world_size=1`,micro-batch 1024,**gradient accumulation 4 → global 4096**,1000 epochs,seed 42;
accum 由 `train_rqvae.py` plumbing 实现(`ACCUMULATION_DIFF.diff`)。
Stage3:单卡,per-rank 1024,150 epochs,beam 20,seed 42,同轮 in-test trace。

## Stage2 指标(9,922,K=256)

| 量 | 值 |
|---|---|
| L1_unique / L1_collision | `253 / 0.97450` |
| L1_norm(容量归一) | `0.01172` → **OK** |
| L1 hard ER | `0.984983` |
| prefix2 unique / collision | `6,431 / 0.351844`(v20: 6,510 / 0.343882) |
| triple unique / collision | `9,573 / 0.035174`(v20: 9,561 / 0.036384) |
| full SID unique | `9,922` |
| 核权 | 权重 `0/0.5/1.0`,K `0.890155/0.993614/1.110925/0.997690`,范围 `1.248012×`,`K<1` `53.98%` |
| target digest | `b99f91be…`,coverage `0.98307` |

## Stage3 指标(24,772 行)

| 指标 | 值 |
|---|---|
| R@5 / R@10 / NDCG@10 | `0.067052 / 0.080090 / 0.062564` |
| hits@10 | **1,984** |
| 首失 L1 / L2 / L3 / full-SID | `14,646 / 6,839 / 785 / 518` |
| 条件 L2\|L1 / L3\|L2 | `0.324610 / 0.761180` |
| 逐层零命中(L1/L2/L3/full) | `0.59123 / 0.86731 / 0.89900 / 0.91991` |
| `er` | `0.984983` |

## 配对差与行级互换

| 参照 | hits | Δhits | Δpp | gained | lost |
|---|---|---|---|---|---|
| v20 #828 | 2,372 | **−388** | −1.566 | 578 | 966 |
| baseline graphm4 | 2,306 | −322 | −1.300 | 612 | 934 |
| #663(无 trace) | 2,404 | −420 | — | — | — |
| base_rq | 2,093 | −109 | −0.440 | 615 | 724 |
| v31 #934 | 1,925 | **+59** | +0.238 | 657 | 598 |
| v29 #930 | 1,940 | +44 | +0.178 | 639 | 595 |
| v28 #928 | 1,824 | +160 | +0.646 | 694 | 534 |
| R2 163 / R2 123 | 2,550 / 2,566 | −566 / −582 | −2.285 / −2.349 | 523/1,089;492/1,074 |

## 判定与剩余差异

- 守卫 **OK**(L1_norm `0.0117`,L1_unique `253 ≥ 128`);
- `1,984 < 2,372` → **负结果,迁移复现失败**;
- v32 核统计与 v20 **逐位相同**,SID prefix 结构也与 v20 接近(prefix2 `0.35184` vs `0.34388`,
  triple `0.03517` vs `0.03638`),但 Stage3 仍低 388;
- 剩余差异候选:① v32 从当前 `graphcoord.py`(无退化子空间规范化)构建目标,v20 用的是带
  `DEGENERATE_RTOL=0.01` 规范化的版本(目标 Procrustes `0.00435`、`mu` max `9.34e-5`);
  ② 单卡累积 vs v20 四卡 DDP 的全局 batch 组成不同(同为 global 4096);
- 下一步应优先验证①:用 v20 的 graphcoord 版本重建目标并重跑第二段。
