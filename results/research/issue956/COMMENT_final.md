## #956 完成:NEGATIVE

| Part | Run | hits | R@10 | Stage4 | R2 |
|---|---|---:|---|---|---|
| A | k64 base R1 | 2,225 | `0.0898192` | PASS | `r2:genrec/473/` |
| A | k64 base R2 | 2,194 | `0.0885677` | PASS | `r2:genrec/474/` |
| A | k64 base R3 | 2,164 | `0.0873567` | PASS | `r2:genrec/475/` |
| B | v36 | **1,931** | `0.0779509` | PASS | `r2:genrec/476/` |

- `baseline_ref_single(k64)=2,225`,`S_single(k64)=2,255`;基线 span 61。
- **v36 = 1,931,比 baseline_ref 低 294 hits**,按判定规则为**负结果(继续诊断)**;守卫 OK(`l1_norm=0.03125`)。
- 配对:R1 gained 509 / lost 803;R2 532/795;R3 522/755。
- 首失结构:L1 `14,841` vs 基线 `12,434–12,942`(+15%);`L2|L1 0.3338` 略升,损失集中在第一层分配。
- k=64 坐标把欧氏基线上限抬到 2,225(冻结 k=32 为 2,092);v36 核权分布 mean 1.0706、range 2.55,
  对产生 28 维近退化谱的 reciprocal diffusion 重加权后,规范化收益被抵消。
- 单卡口径:`world_size=1` / micro-batch 1024 / accum 4 / global 4096;四卡数字仅披露。
- 证据:`results/research/issue956/`(CONTRACT/DIAGNOSIS/REPORT/VERDICT/PAIRED_ANALYSIS/tree sums);
  未做多种子/消融,未改核心机制。关闭 #956。
