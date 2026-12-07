## Issue #798 完成：MME-SID (MM-RQ-VAE) 机制对齐

### 固定身份

- ARM：`stage2_RQ-VAE/reproduce/TIGER_2018_mmesid_rq`
- 候选提交：`66b270ec5025dc7bc178368212bd72cceb333c9f`
- 配置 SHA-256：`00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- 论文：`arXiv:2509.02017v1`
- 官方代码：`Applied-Machine-Learning-Lab/MME-SID@691b4604d548be8de4ce6f98626ce62a58480591`

### 实现

- `mme_sid.py:42` tllib 等价 `GaussianKernel(alpha=0.5)`（running `sigma^2`）。
- `mme_sid.py:87` tllib 等价 MK-MMD（非线性 index matrix + `2/(n-1)`）。
- `mme_sid.py:106` `info_nce` 等价 InfoNCE（归一化余弦、温度 0.1、对角正样本）。
- `mme_sid.py:120` 总损失：`recon*(MK-MMD_main+MK-MMD_collab) + 1.0*(RQ_main+RQ_collab) + 0.01*InfoNCE(x_q,y_q)`。
- `mme_sid.py:185` 按样本数加权的 chunk loss share。
- `model/model.py:18` 双分支 RQ-VAE；只有语义分支导出 SID。
- `train_rqvae.py:263` 加载 `collab_354.npz` 的 64 维冻结协同特征并按 item id 对齐。
- `train_rqvae.py:362`/`:379` 计算双分支总损失并按样本数加权反向。
- `train_rqvae.py:438`/`:497` 导出并重载语义 SID。

### 双模态适配

论文使用 collaborative + textual + visual 三模态；本项目无图像模态。最小适配为：

- 主分支：Stage-1 `sentence_t5.npy`；
- 辅助分支：冻结的 64 维协同特征 `results/research/issue354/collab_354.npz`；
- 辅助分支只参与 MK-MMD 和 InfoNCE，不导出 SID；
- 两分支都保留冻结 RQ-VAE 路径（Euclidean 残差、K-Means 初始化、训练末层 Sinkhorn、推理硬 argmin）。

### 对齐结果

| 行为 | 最大绝对误差 | 阈值 | 结果 |
|---|---:|---:|---|
| MK-MMD 前向/反向 | `1.21e-08` | `1e-6` | PASS |
| InfoNCE 前向/反向 | `0.0` | `1e-7` | PASS |
| 双分支 RQ 前向 | `1.19e-07` | `1e-6` | PASS |
| 总损失 + 全参数梯度 | `4.47e-08` | `2e-5` | PASS |
| 样本数加权 chunk share | `0.0` | `1e-12` | PASS |
| 真实入口 1-epoch 冒烟 | 有限损失、9,922 SID 导出 | — | PASS |
| checkpoint 重载 | `differing_items=0` | `0` | PASS |

1-epoch 冒烟的 raw collision 为 `0.951320`，仅是实验记录，不是对齐判据；未启动正式 Stage2/Stage3。

### 证据与审计

- 对齐证据：`results/research/issue354/mechanism_evidence/TIGER_2018_mmesid_rq/alignment/66b270ec5025dc7bc178368212bd72cceb333c9f__00ed04f4b50e__issue798.json`
- 详细指标：`results/research/issue798/alignment_metrics.json`
- 冒烟：`results/research/issue798/smoke.log`、`results/research/issue798/smoke/reload.json`
- `audit_ten.py`：`ALIGNED (18/18)`，其中 `MME-SID [ALIGNED]`。

判定：`ALIGNED`。按十机制复现验收口径，机制对齐完成，关闭本 Issue。
