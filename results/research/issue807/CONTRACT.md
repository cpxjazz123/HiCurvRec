# Issue #807 — DRQ-VAE+CL 对齐版完整运行

## 固定身份

- ARM: `stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq`
- Candidate commit: `8a60a46b0dfbd337ca69360e30fdbb611d32d968`
- Source digest: `a678170c1c98a466e0c74c1b0f355033a68f2f7a6a0b8bc0690dce4697ec93dd`
- Alignment evidence: `results/research/issue354/mechanism_evidence/TIGER_2018_drqcl_rq/alignment/8a60a46b0dfbd337ca69360e30fdbb611d32d968__noconfig__issue804.json` (`ALIGNED`, 7/7)
- Reference: `arXiv:2606.01844v1`

## Issue 要求

1. 固定上述版本执行 1 次完整 Stage2（1000 epochs）与 1 次完整 Stage3（150 epochs，beam=20）。
2. 不调参、不改机制、不换 seed、不重复正式训练。
3. 如实记录 Stage2 Run ID、碰撞率、逐层占用、`O_pi`/`K_eff`、checkpoint 重载一致性。
4. 如实记录 Stage3 generation、`test_R@5`、`test_R@10`、`test_NDCG@5`、`test_NDCG@10`、in-test `decode_trace.npz`、`rank_mismatches`。
5. 产物登记归档，完成后关闭 Issue（失败或坍缩也记录并关闭）。

## 执行模式

- INFRA_MODE: `FROZEN`（Issue 只授权运行，不授权改公共 Infra）。
- 机制树与配置保持不变；不修改 `train_rqvae.py`/`drqcl.py` 的机制常量。
- 当前可见 GPU：1 张 A100-SXM4-40GB。仓库单卡分支由 `GENREC_SINGLE_GPU=1` 声明；Stage2 以单卡跑完全部 1000 epoch，global batch 保持 4096。若 Stage3 走单卡分支，记录 trainer SHA 与实际 batch 偏差。

## 判定

Issue 的完成条件是“完整运行并如实记录”，不是 Recall 门槛；结果正面或负面都按实际记录。
