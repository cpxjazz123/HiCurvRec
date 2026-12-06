@cpxjazz123 已完成 HyperVQ（arXiv:2403.13015）第 5 组的机制实施、论文闭式对照与 1-epoch 冒烟；按本 Issue 要求未启动正式 Stage2/Stage3。

- 固定树：`stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq`，commit `e4ca3ed8707f`；配置保持 `CODEBOOK_NUM=3`、`CODEBOOK_SIZE=[256,256,256]`、`CODEBOOK_DIM=32`、`BETA=0.25`、1000 epochs、batch 4096、LR 0.001、seed 42，仅将 `VQ_TYPE` 设为 `hypervq`。
- 实现（文件/行号）：Poincaré `exp_0^c`/`log_0^c` 与安全投影 `model/hypervq.py:37,72`；Möbius 加法 `:61`；单向双曲 MLR 与超平面闭式距离 `:83`（Eq. 4–6）；硬 Gumbel-Softmax ST `:114`；`(a_k,r_k)`、eval argmax、Eq. 9 `z_q=r_k[a_k]` `:130`；KMeans→Eq. 9 初始化 `:177`；3 层残差循环 `model/layers.py:290`；按样本数加权的单卡分块反向 `train_rqvae.py:226`。
- 独立对照：`tests/test_hypervq_reference.py` 用与候选无关的标量 Eq. (1)–(9) 实现，固定 Gumbel 噪声逐项比较 `z_h`、`q_k`、MLR logits、`z_q`、总损失、`a_k.grad`/`r_k.grad`/输入梯度；全部通过（多数最大误差 0，exp/safe 4.60e-8，已知超平面距离 1.11e-16）。`tests/test_chunk_weighting.py` 3 项通过（2+1 与 1+2 分块等于整批，旧等分规则可检出偏差）。
- 真实入口 1-epoch：`check_entry` PASS；loss `2.429e-4`，`(a_k,r_k)` 有限，9,922 件导出；`export_check --rewrite` 得到 `differing_items=0`（`original_differing_items=31`，`same_l1=same_l3=1.0`），fresh reload `differing_items=0`。注意首轮 SID 碰撞率 `0.7315`、占用 `20/143/135`，高于 Stage3 碰撞闸门，因此该冒烟 SID 明确不是 Stage3 准入；本 Issue 也未授权正式训练。
- 审计：`audit_ten.py` 判定 `HyperVQ [ALIGNED]`，整体 16/16 ALIGNED。
- 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_hypervq_rq/alignment/e4ca3ed8707f__49ada7707108__arXiv_2403_13015.json`、`results/research/issue782/SMOKE.json`、`results/research/issue782/REPORT.md`。
