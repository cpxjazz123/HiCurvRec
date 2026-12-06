# Issue #721：R3-VAE 分块重构按商品数加权

## 问题

单卡 9892 个训练商品被拆成 4096 + 4096 + 1700 三块。旧训练循环对每块算 `F.mse_loss`，再统一 `/ n_chunks` 后累加，尾块 1700 个商品与 4096 块权重相同；首个大块的重构损失梯度是单批的 2.406 倍，尾块只有 0.415 倍。Eq. (11) 的 per-item 重构项被改变，且偏差固定偏向靠前的大块。

## 修复

`r3_reconstruction_share(loss, chunk_items, epoch_items)` 返回 `loss * chunk_items / epoch_items`；训练循环累加各块 share。SC/PD 仍按每块值除以 `n_chunks` 聚合，分组、硬码与 λ 不改。等分块时新旧规则完全一致。

## 证据

`results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/alignment/4f01965a5438__noconfig__issue721.json`：

- 2+1 与 1+2 真实 R3 编码器/RQ/解码器（非均匀样本 MSE 0.0564/1.260/12.69）：旧规则最大 loss/全参数梯度误差 2.005、1.153；新规则 4.77e-7；阈值 1e-6。
- 4096/9892 与 1700/9892 的 epoch share 精确为 0.414071977、0.171856045。
- 等分块 2+2：新旧误差均 1.49e-8。
- 同切分 SC/PD：逐块指标与独立全 SID 元组参考误差 0，拼接硬三元组等于整批标签；同切分 SC/PD 对 encoder/RQ 的梯度贡献与独立 `metric_losses` 参考误差 0（8 个参数张量）。
- R3 全量 21/21；隔离 diff 仅 `train_rqvae.py` 与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。
