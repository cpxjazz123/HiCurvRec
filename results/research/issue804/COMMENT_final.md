## Issue #804 完成：DRQ-VAE+CL 机制对齐

### 固定身份

- ARM：`stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq`
- 候选提交：`8a60a46b0dfbd337ca69360e30fdbb611d32d968`
- Source digest：`a678170c1c98a466e0c74c1b0f355033a68f2f7a6a0b8bc0690dce4697ec93dd`
- 论文：`arXiv:2606.01844v1`，`reprodce_data/md/06_DRQ.md`
- 基线 `TIGER_2018_drqk_rq` 未修改。

### 实现

- Stage 1：`model(..., continuous=True)`，RQ 栈与 STE 完全移出计算图；重建为逐样本平方 L2。
- `drqcl.py`：`λ=0.3`，InfoNCE 温度 `0.1`；正对只来自冻结训练集 `seen_history[-1] -> target`；屏蔽自身及已知同批正例。
- Stage 1 RQ 参数零梯度、零更新。
- Stage 2：冻结 encoder 后执行 `drqk.residual_kmeans_refit`，写回码本，导出 `item_sids.json` / `sids_for_hgrec.npy`，并记录 Eq. (1) `O_pi` / `K_eff`。
- 固定常量：`CODEBOOK_NUM=3`、`CODEBOOK_SIZE=(256,256,256)`、`CODEBOOK_DIM=32`、`BETA=0.25`、`EPOCHS=1000`、`BATCH_SIZE_PER_RANK=4096`、`LR=1e-3`、`SEED=42`。

### 验证

- 单元测试：`7 passed`。
- 1-epoch 真实入口 smoke：
  - loss `2.85658345`，recon `0.38810945`，InfoNCE `8.22824669`
  - Stage 2 K-Means 后 raw collision `0.039206`
  - 9,922 件 SID 导出；checkpoint 重载 `differing_items=0`
- 对齐证据：`results/research/issue354/mechanism_evidence/TIGER_2018_drqcl_rq/alignment/8a60a46b0dfbd337ca69360e30fdbb611d32d968__noconfig__issue804.json`
- `audit_ten.py`：`ALIGNED (19/19)`，`DRQ-VAE+CL [ALIGNED]`。

未启动 1000-epoch 正式 Stage2 或 Stage3。按 Issue 完成条件关闭。
