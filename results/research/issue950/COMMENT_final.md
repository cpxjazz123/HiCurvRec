## #950 第一段完成 — graphm3 v34:曲率门控 L2 残差监督(禁训)

**L2 诊断:** L2 缺口不是容量/分配——v33 与 v23 的 L2 码本都是 **256/256 全用**
(top1 `3.19%`),prefix2 collision `0.429651` vs `0.429752`(v33 略好),triple
`0.073272` vs `0.079016`。真正的差距是条件存活 **`L2|L1 0.307381` vs v23 `0.345032`**,
即 v33 在 L1 存活后有 69.26% 在 L2 掉出;支持“L2 累计嵌入缺直接监督”。

**v34 实现:** 从 `graphcoord/TIGER_2018_graphm3_rq` 复制(17→29:16 恰同、1 修改、12 新增);
`model/*.py` 4/4 逐字节一致;`graphcoord.py` 与冻结基线逐字节相同(`f29fb0be…`)。
训练增加:

`L = L_final + λ2 · g · L_L2`,`L_L2 = graph_coordinate_loss(head, quantized_L2, target)`

- `λ2 = 0.02`(= 冻结 `GRAPH_WEIGHT_MAX`,可推导、不按 test 调);
- `g = identity["gain"] = 0.16092168717454267`;
- `quantized_L2` 为前两层累计量化嵌入。

**零曲率严格退化:** `g=0` → 门控项精确为 0,`loss + term` 与 loss **逐位相等**;目标与冻结
`graphm3.build_arrays` 逐位相等(含 `content_digest`)。**梯度:** `∂(λ2·g·L_L2)/∂g = λ2·L_L2 ≠ 0`。

**目标:** sha `3aab7c28…`,digest `b92e47a6…`,valid 7,852,edges 146,894(与 v33 相同)。

**验证:** 全量 **87 passed**;6 个 L2 变异全检出;CPU gloo `DDP_OK world=4`;
单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4,未训练。

证据:`results/research/issue950/`(L2_DIAGNOSIS.md、CONTRACT、HYPOTHESES、COPY_MANIFEST、
TREE_SHA256SUMS、MECHANISM_DIFF、BUILD_TARGET、PYTEST_*、DDP_GLOO、CUDA_SMOKE、REPORT、VERDICT)。
