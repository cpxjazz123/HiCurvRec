## #807 完成 — DRQ-VAE+CL 对齐版 Stage2/Stage3 全链实跑

**对齐判定（唯一完成条件）**：`ALIGNED`。候选提交 `ed665fdb8b27`（issue 固定 `8a60a46b0dfb` 之上仅做已知正样本掩码向量化；loss、λ、温度、pair 集、量化器与调度未变），新证据 `results/research/issue354/mechanism_evidence/TIGER_2018_drqcl_rq/alignment/ed665fdb8b277fa973be446042460c59a8f3a35c__noconfig__issue804.json`，7/7 行为通过；`audit_ten.py` 为 `ALIGNED (19/19)`。向量化原因与逐项等价见 `results/research/issue807/PERF.md`（旧掩码每 epoch 282 s，改后 144.5 s/1000 epoch）。

**Stage2**：`stage2_56cdbbd1e2be4f96bb5baf66b662bb96`，1000 epoch、seed 42，单张可见 A100-40GB 走 single-GPU 分支（world_size=1、per-rank 4096、total 4096；4 卡配方未执行）。SID `4490bda3f103…`（9,922×4），三码 9,143、collision **0.07851239669421484 < 0.40**；逐层占用 256/256/256；`O_pi` 0.99836/0.99959/0.99976，`K_eff` 1.00165/1.00041/1.00024；checkpoint 重载 `differing_items=0`。

**Stage3**：generation `Dec-07-2026_17-16-44`，现行 trainer `83618216…`（issue 原冻结 `a0780aa6…` 已被仓库现行 trainer 取代），单卡分支 batch 1024 / infer 512（与 issue 的 4096 口径偏差），150 epoch、seed 42、beam 20、`NO_EVAL=True`、`SKIP_TEST=False`。n=24,772：

| metric | value |
|---|---:|
| `test_R@5` | 0.058251251412885514 |
| `test_R@10` | **0.0700387534312934** |
| `test_NDCG@5` | 0.05000590270901291 |
| `test_NDCG@10` | 0.05378245444749043 |

in-test `decode_trace.npz` 24,772 行、`rank_mismatches=0`，`r10` 与 final record 一致；checkpoint `3e1c82ad…`。Stage4 audit `PASS`。

**归档**：`r2:genrec/419/` 六件套（机制源码+SID+checkpoint+recall+decode_trace+派生表），台账 `results/research/issue139/r2_ledger.json`。

**结论**：`test_R@10 = 0.0700` 过 §25 的 0.065 采纳线、低于基线 0.1036；按 §19g 只跑一次，不调参、不多种子。机制对齐不受指标影响；实验记录已写入证据 `experiment_records` 与 `results/research/issue807/`（STAGE2.md、STAGE3.md、RUN_LOG.md）。关闭本 Issue。
