# Issue #934 REPORT — graphm4 K_geo v31 第二段(单卡 Stage2/3/4)

## 结论

**1,925 / 24,772 hits(`test_R@10 = 0.0777087`),`AT_OR_BELOW_V20`。**
按 issue 判定:`≤2,372` → **负结果/无提升**,下一步继续分析 m4 的核强度。
v31 相对 v29(#930,1,940)差 15 hits(0.06pp),相对 v28(#928,1,824)高 101 hits;
相对 v20(2,372)差 447、相对 #663(2,404)差 479。守卫 OK,计入机制判定。

## 身份

| 项 | 值 |
|---|---|
| Stage2 run | `stage2_6705c20be9474a23aca7a5cf8d413bfd` |
| SID sha256 | `648d80c3143bf9ac549a7c4d655cc64031ec6ce8e17688f147ed1f69dedde796` |
| Stage3 generation | `Dec-08-2026_21-50-28` |
| checkpoint sha256 | `a596942caf30fcc383333c5b08e7acf4c93fbea93940759964065b9e59a4ccad` |
| Stage4 | **PASS**,`archive_ready=true`,`issues=[]` |
| R2 | **`r2:genrec/453/`**(57 files) |
| 机制 SHA | `ca3fd65d43ab`(核心机制零改动) |

## 单卡口径

`world_size=1`,micro-batch 1024,**gradient accumulation 4 → effective global batch 4096**,
1000 epochs,seed 42;acc 由 `train_rqvae.py` 的 plumbing 实现(`ACCUMULATION_DIFF.diff`)。
Stage3:单卡,per-rank 1024,150 epochs,beam 20,seed 42,同轮 in-test trace。

## Stage2 指标(9,922 商品,K=256)

| 量 | 值 |
|---|---|
| L1_unique / L1_collision | `251 / 0.97470` |
| L1_norm(容量归一) | `0.01953` → **OK** |
| L1 hard ER | `0.983975` |
| L2_unique / L2 collision / L2\|L1 | `256 / 0.97420 / 0.00747` |
| L3_unique / L3 collision / L3\|L2 | `256 / 0.97420 / 0.00410` |
| 三码 collision | `0.04062`(<0.4 Stage3 门) |
| entropy L1/L2/L3(norm) | 见 `STAGE2_METRICS.json` |
| 核权 | caps `1.082530/1.123795`;K `0.877411/1.0/1.132548/1.007110`;范围 `1.290784×`;`K<1` `50%`;`p=2.0` |

## Stage3 指标(24,772 行)

| 指标 | 值 |
|---|---|
| R@5 / R@10 / NDCG@10 | `0.063943 / 0.077709 / 0.060096` |
| hits@10 | **1,925** |
| 首失 L1 / L2 / L3 / full-SID | `14,596 / 6,869 / 855 / 527` |
| 条件 L2\|L1 / L3\|L2 | `0.324980 / 0.741458` |
| 逐层零命中(L1/L2/L3/full) | `0.58921 / 0.86650 / 0.90102 / 0.92229` |
| `er` | `0.983975` |

## 配对差与行级互换

| 参照 | hits | Δhits | Δpp | gained | lost |
|---|---|---|---|---|---|
| v29 m4(#930) | 1,940 | **−15** | −0.061 | 608 | 623 |
| v28 m4(#928) | 1,824 | +101 | +0.408 | 666 | 565 |
| v20(#828) | 2,372 | −447 | −1.804 | 531 | 978 |
| baseline graphm4 | 2,306 | −381 | −1.538 | 548 | 929 |
| base_rq | 2,093 | −168 | −0.678 | 577 | 745 |
| R2 163 graphcoord | 2,550 | −625 | −2.523 | 475 | 1,100 |
| R2 123 beh | 2,566 | −641 | −2.588 | 447 | 1,088 |
| #663(无 trace) | 2,404 | −479 | — | — | — |

## 判定

- 守卫 **OK**(L1_norm `0.0195`,L1_unique `251 ≥ 128`);
- `1,925 ≤ 2,372` → **负结果/无提升**,不计为 v31 迁移成功;
- 相对 v29(−15)与 v28(+101)显示 p=2.0 的 caps 减弱并未恢复 m4 的召回,核强度不是 m4 落后 v20 的主因;下一步继续分析 m4 的核强度/目标质量。
