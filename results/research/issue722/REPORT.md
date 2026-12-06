# Issue #722：R3-VAE 式 (11) 重建坐标归约

## 问题

论文式 (11) 将逐商品重建写成向量平方 L2 范数，正文称 MSE 但列式未除以潜空间宽度 D。旧训练入口和 `RQVAE.compute_loss` 都使用默认 `F.mse_loss`，同时平均商品与坐标；D=32 时重建项只有列式的 1/32，λ=0.01 的 SC/PD 项相对被放大 32 倍。

## 修复

新增 `r3.reconstruction_loss(reconstructed, target)`：`(x_hat-x).square().sum(dim=-1).mean()`，即坐标求和、商品等权平均。`train_rqvae.py` 的真实训练循环与 `model/model.py::RQVAE.compute_loss` 共用该定义；λ、优化步骤、重建向量来源和 SC/PD 接法不变。

## 证据

`results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/alignment/d6dbeb7fd8c2__noconfig__issue722.json`：

- 二维 `(1,2)/(0,3)` 反例：旧 MSE 3.5，列式 7；`dL_rec/d(x_hat)` 与 `2(x_hat-x)/N` 误差 0；D=1 与 MSE 相同。
- D=32 真实 RQVAE：`compute_loss` 重建标量、总损失和 12 个参数张量梯度与独立列式参考误差均为 0。
- 修正归约后 #721 商品权重仍成立：3 商品 2+1、1+2、单批与 4 商品 2+2、单批，最大误差 5.96e-8。
- 同切分 2+2 的 SC/PD 值、硬三元组、encoder/RQ 梯度贡献不变。
- R3 全量 28/28；`audit_ten.py` 10/10 ALIGNED。未运行完整 Stage2 或 Stage3。
