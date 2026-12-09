# Issue #977 PRQ-KMeans v2 对齐报告

日期：2026-12-09。对象：`stage2_RQ-VAE/reproduce/TIGER_2018_prq_rq`（post-hoc tokenizer）。未启动正式 Stage2/Stage3。

## 1. 论文与实现

- 论文：`arXiv:2608.24207v2`（`reprodce_data/md/29_PRQ-KMeans.md` L115–220、L291、L483）；无官方仓库。
- 机制：全局分量移除 → 逐层 Top-k 余弦软质心细化（`k=2`、`β=15`、25 次迭代）→ 硬余弦选码 → 投影残差 `v*=r-(rᵀc/||c||²)c` 并 L2 归一化。
- 项目适配：冻结 `3×256×32`，Sentence-T5 768-d 经 PCA 降到 32-d（`approximate_adaptation`）；post-hoc 全量拟合，无 decoder/梯度目标。
- 树：`prq.py`（fit/encode/diagnostics）、`model/model.py`（checkpoint + `get_indices`）、`train_rqvae.py`（framework 入口，导出 SID/checkpoint）。

## 2. 测试

`genrec_env_v2/bin/python3.9 -m pytest stage2_RQ-VAE/reproduce/TIGER_2018_prq_rq/tests -q` → **6 passed**。

覆盖：投影残差正交与闭式解、最小变动性质、全局移除改变首层分配、Top-k 权重归一与 `k=1` 硬分配退化、逐层递归单位残差、导出/重载一致（且无 decoder）。

## 3. 拟合与导出

|项|值|
|---|---|
|数据|9,922 商品，PCA 768→32（seed 42）|
|超参|k=2、β=15、25 次迭代/层、码本 3×256×32|
|collision|**0.054324**|
|active|256 / 256 / 256|
|perplexity|237.59 / 250.54 / 253.88|
|O_pi|0.012928|
|K_eff|**77.351**|
|重载|官方 `item_sids.json` 差异 **0/9,922**|

投影恒等式（`projection_check.json`）：逐层 `max|v·c| = 6.4e-16`，闭式解与下一层残差误差 0，残差范数 1.0±2e-16，全局均值正交误差 3.25e-8。

## 4. 无 epoch 等价诊断

post-hoc 无 epoch 概念，用 k/迭代数对照（`scan.json`）：

|k|iters|collision|active|K_eff|
|---|---|---|---|---|
|1|25|0.05211|256³|80.30|
|2|10|0.05372|256³|71.64|
|2|25|**0.05432**|256³|77.35|
|5|25|0.05967|256³|62.14|

无坍缩：collision 0.052–0.060、K_eff 62–80。

## 5. v2 证据

- 候选提交 `3514cbad2ea3`；source_digest `cff17420…`；config `75e3c1fb…`。
- 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_prq_rq/alignment/3514cbad2ea3__75e3c1fb6600__arXiv_2608.24207v2.json`
- `adaptation_level=approximate_adaptation`；`parameter_alignment` 明确 batch/lr/step/loss 为 N/A（post-hoc），记录 k/β/iterations/codebook/PCA。
- `scale_audit` 记录“无梯度目标”（零项，不伪造梯度），实际审计为投影恒等式。
- `audit_ten.py --all`：**PRQ-KMeans [ALIGNED]，全仓 27/27 ALIGNED**（同时把 75 份历史证据中 `SOURCES.md` 的哈希刷新到当前文件，仅为哈希同步，未改判定/行为）。

## 6. 判定

机制在真实 fit/export 路径上完成对齐，判 **ALIGNED**。未建正式训练、未启动 Stage3。
