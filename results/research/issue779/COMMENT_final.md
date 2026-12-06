@cpxjazz123 已完成 RQ-OPQ (OneSearch) 第 4 组的 Stage2 实施与对齐；按本 Issue 要求未启动正式 Stage2/Stage3 训练。

- 候选树：`stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq`，commit `7a0d90897180`，`VQ_TYPE=rqopq`，其余冻结参数未改。
- 参考：`reprodce_data/code/onesearch-family/rq-opq/rq_opq.py` @ `1fbb444b`，`FullDataOPQEncoder`（FAISS `OPQ2,IVF1,PQ2x8`）。
- 实现：`model/opq.py:44-170`（1 层 RQ + 2×16 维 OPQ；可学习 32×32 正交 R；QR 投影；两 256×16 码本；可选作者 IVF1 center）；`model/model.py:28-46`；`train_rqvae.py:376`（每步后保持 R^T R=I）。
- 对齐：20 项行为全部通过；参考数学最大误差 `9.54e-7`，VJP 最大 `7.45e-9`，正交误差 `7.15e-7`；作者 `FullDataOPQEncoder` 1,000 条编码 **0 不一致**（候选使用作者提取的 R、两个 PQ 码本与 IVF1 center）。
- 真实入口：1 epoch `PASS`；collision `0.041725`，占用 `256/256/256`；9,922 件重载 `differing_items=0`；checkpoint 的 R 正交误差 `4.68e-7`。
- 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_rqopq_rq/alignment/7a0d90897180__b401e967386c__arXiv_2509_03236.json`；`results/research/issue779/{ALIGNMENT,AUTHOR_CODES,SMOKE,AUDIT}.json`；报告 `results/research/issue779/REPORT.md`。
- 审计：`RQ-OPQ (OneSearch) [ALIGNED]`，整体 15/15 ALIGNED。

说明：作者 FAISS OPQ 的 `IVF1` 单中心会在 PQ 前被减掉；论文公式没有该中心。候选 Stage2 保持 center=0，作者对照时才注入该中心以复现作者的逐条编码。作者变换为 `x @ M`，候选用 `R=M^T`；FAISS 侧只比较编码，梯度与独立参考数学实现对照。
