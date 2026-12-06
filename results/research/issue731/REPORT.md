# Issue #731：GRIT-VQ 整组机制对齐与回归

## 固定身份

- ARM：`TIGER_2018_grit3_rq`
- 生产基线：`ed062526a4a374d9261d5ed483fa6c5f40563ce8`
- 配置：`VQ_TYPE="grit"`、`BETA=0.25`、`CODEBOOK_SIZE=[256,256,256]`、`CODEBOOK_DIM=32`、`rank=8`、`spectral_bound=1.0`、`alpha=0.5`。
- 论文：GRIT-VQ arXiv:2602.01140 §4.1–4.3 式 (2)、附录 A.3。

## 修复

`train_rqvae.py` 原先把每个块损失除以 `len(loader)`，4096+4096+1700 时尾块商品权重更高。新增 `chunk_loss_share(loss, chunk_items, epoch_items)`，按商品数加权累加，日志同步累加加权 share。2+1/1+2 与单批的最大误差 `9.31e-8`，旧规则误差 `4.38e-2/2.04e-2`。

## 机制核对

- **式 (2) 半径代理**：`z_q = z + r * sg[(z_hat-z)/r]`，`r=||z_hat-z||^0.5`；前向硬码误差 `1.49e-7`，编码器解析梯度误差 `5.96e-8`。
- **低秩集成变换**：`E' = row_normalise((A B^T) E W_eff)`，`rank=8 < K=16`；`W_eff` 谱范数 `1.0`；`A/B/E/W` 都收到共享梯度。
- **真实多层实例**：`RQVAE` 的每一层都是 `GritVQLayer`；`total = reconstruction + quantization` 误差 `7.45e-9`；checkpoint 重载后 SID 逐位一致。
- 全量 GRIT `12 passed`；`audit_ten.py` 10/10 ALIGNED。

## 约束

未启动完整 Stage2/Stage3，未调参、未重复训练、未修改历史臂。证据见 `results/research/issue354/mechanism_evidence/TIGER_2018_grit3_rq/alignment/`。
