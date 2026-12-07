# Issue #813 — HiD-VAE 对齐版完整 Stage2/Stage3

## 固定身份

- ARM: `stage2_RQ-VAE/reproduce/TIGER_2018_hidvae_rq`
- Issue 锁定提交: `356d0074ad7c687b5714ee947ae87f4d6f4f3e86`（source digest `0ae8610d…`）
- 实际执行提交: `f9036ad40de34ec8e2c4d3b6f679373a6d96d0cb`（source digest `bbe8e7a6…`）
  - `356d0074ad` 未包含 `model/` 包，不能独立运行；`f9036ad40d` 仅补齐同一冻结 RQ-VAE model 包并在三个文件加了一行 provenance docstring，机制代码未变。
  - 对齐证据：保留 `356d0074ad…__issue811.json` 为历史；当前候选证据 `f9036ad40d…__issue811.json` 为 `ALIGNED`（9/9 行为）；`audit_ten.py` 20/20 ALIGNED。
- 论文: `arXiv:2508.04618v2`，`reprodce_data/md/20_HiD-VAE.md`（无可用官方仓库）

## 冻结协议

`EPOCHS=1000`、`BATCH_SIZE_PER_RANK=4096`、`LR=1e-3`、`WEIGHT_DECAY=1e-4`、AdamW、`SEED=42`、`CODEBOOK_NUM=3`、`CODEBOOK_SIZE=(256,256,256)`、`CODEBOOK_DIM=32`、`BETA=0.25`、`VQ_TYPE="vq"`、`TAU=0.07`、`BETA_SUP=1.0`、`BETA_UNIQUE=2.0`、`UNIQUE_MARGIN=0.9`、`FOCAL_GAMMA=2.0`、`TAG_LEVEL_SIZES=(32,128,512)`。

Stage3 冻结协议：150 epoch、seed 42、beam 20、`NO_EVAL=True`、`SKIP_TEST=False`；issue 原始 trainer `a0780aa6…`，如走仓库现行单卡分支则使用当前 trainer 并如实记录 SHA 与 batch 偏差。

## 执行要求

1. 严格执行 1 次完整 Stage2（1000 epoch）与 1 次完整 Stage3（150 epoch）；不调参、不改机制、不多种子。
2. 单张可见 A100-40GB：Stage2/Stage3 走 `GENREC_SINGLE_GPU` 单卡分支，如实记录 world_size 与 global batch。
3. 记录 Stage2 Run ID、三码碰撞、逐层占用、checkpoint 重载；Stage3 generation、R@5/R@10、NDCG@5/NDCG@10、in-test decode_trace 与 `rank_mismatches`。
4. 三码碰撞 ≥0.40 时按越闸流程用 `waive_collision`，SID 质量判决保留实测值并标注 `collision_gate_waived`。
5. 产物登记 R2 六件套并跑 Stage4 audit；完成后关闭 Issue（失败也记录并关闭）。

## 执行模式

- INFRA_MODE: `FROZEN`（只授权运行，不授权改公共 Infra）。
- 不修改训练器常量；不重跑同一机制。
