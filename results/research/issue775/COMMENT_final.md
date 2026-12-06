@cpxjazz123 已完成 DIGER (`AutoSigmaGumbel`) 的 Stage2 实施与对齐；按本 Issue 要求未启动正式 Stage2/Stage3 训练。

- 候选树：`stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq`，commit `3867097baee9`，配置 `VQ_TYPE=diger`，其余冻结参数未改。
- 参考：`reprodce_data/code/DIGER/vq.py` @ `26348733`，`AutoSigmaGumbel`（87–179 行）与 `VectorQuantizer` 的 l2/learnable-sigma 路径（964–1230 行）。
- 实现：`model/auto_sigma.py:29-109`（Gumbel-softmax、硬选码 STE、eval argmax、双段不确定性损失）；`model/diger.py:34-76`（逐层 sigma、`ret@codebook`、残差递推、commitment/codebook）；`model/layers.py:315-318,348-359`；`model/model.py:38-41,62-67`；`train_rqvae.py:366-381,495`。
- 对齐：27 项行为全部通过，最大绝对误差 `8.35e-7`。3 层 sigma 梯度的单测最坏值 `2.03e-6`，阈值 `1e-5`；差异来自候选 squared-Euclidean 与作者 l2 分支的 float32 求和顺序，不是公式差异。
- 真实入口：1 epoch `PASS`；loss `0.0383974`，collision `0.039609`（L1/L2/L3 占用 256/256/255）；sigma 1.0 → `0.9999933243`（每层 −`6.6757e-6`）；9,922 件 SID 重载 `differing_items=0`（重载 vs trainer、两次重载均 0）。
- 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_diger_rq/alignment/3867097baee9__0279bc86ba53__arXiv_2601_19711.json`；`results/research/issue775/{ALIGNMENT,SMOKE,AUDIT}.json`；报告 `results/research/issue775/REPORT.md`。
- 审计：`DIGER [ALIGNED]`，整体 14/14 ALIGNED。

说明：论文 SDUD 公式与作者代码的双段损失不同；本 Issue 以作者代码为准，证据中已记录该差异。重载导出必须使用 trainer 的 `set_float32_matmul_precision("high")`，默认 `"highest"` 会翻转 33 个近 tie 的 L3 分配（运行时状态差异，非 checkpoint 差异）。
