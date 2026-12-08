# Issue #948 VERDICT — graphm3 v33 实施修复

## 判定:**PASS**

1. **冻结 graphcoord 恢复**:`stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v33_rq/graphcoord.py` 与
   `graphcoord/TIGER_2018_graphm3_rq/graphcoord.py` 逐字节一致(sha `f29fb0be…`);
   `v23_framework_files_retained=[]`。
2. **只保留 v23 核形状**:alpha-gated centering(`z_bal = z - alpha*q50(z)`),m3 `alpha=0` 不居中;
   权重 `2.0/0.5/0.2`、`amplitude=f_bal`、caps/gain 不变。
3. **零曲率严格等价**:`g=0`/零曲率返回 `K≡1`,目标与冻结 `graphm3.build_arrays` 逐位相等,
   覆盖 `raw/coords/mu/sd/valid/item_ids/content_digest`。
4. **目标差异如实记录**:v33(冻结 graphcoord)目标 vs v23 目标 Procrustes **`0.353003`**,
   源于彼此 `graphcoord` 的退化子空间处理差异;这是允许的 lineage 差异,不再通过替换 graphcoord 消除。
5. **测试**:74 passed(含 4 项 centering 专项);gloo world=4 `DDP_OK`;单卡 CUDA `CUDA_OK`。

| # | 要求 | 结果 |
|---|---|---|
| C1 | 恢复冻结 graphcoord | PASS(zero diff) |
| C2 | 仅保留 alpha-gated centering | PASS |
| C3 | 零曲率含 digest 逐位 | PASS |
| C4 | Procrustes 差异记录 | `0.353003`,已记录 |
| C5 | 单测/变异/gradcheck/拓扑 | 74 passed |
| C6 | gloo + CUDA | PASS |
| C7 | 禁止项 | 未触碰 |

结论:修复后 v33 与冻结基线可比(判定线 `S_single=1,902`),可进入白盒审查;审查零缺陷后才签发第二段。
