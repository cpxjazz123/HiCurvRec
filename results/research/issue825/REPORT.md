# Issue #825 — LETTER v2 对齐版完整 Stage2/Stage3

## 固定身份

- ARM / 树：`stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq`
- 候选提交：`189143ec0e682ece167ef401e21407140da9377a`；审计 source digest `f5ee7d9ef89c…`；框架 smoke digest `5f2f7b8d3282…`
- 配置 SHA-256：`065134ee84335be4b4e73aa1b127a0b341add6f13f93078c7bda58a7f0be18ae`
- 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_letter5_rq/alignment/189143ec0e68__065134ee8433__issue824.json`（`ALIGNED`，8/8 behaviors，12 passed）
- 运行模式：本机仅 1 张可见 A100-40GB，Stage2/Stage3 均走单卡分支（`world_size=1`）；如实记录。

## Stage2（1000 epochs，单次）

- Run ID：`stage2_fd14d9d6ce26442da666ebaae04c32dd`；固定工作区 `results/stage2_RQ-VAE/_runs/stage2_fd14d9d6ce26442da666ebaae04c32dd/TIGER_2018_letter5_rq/`
- 合同：batch 1024、LR 1e-3（`LR_SCHEDULE="none"` 常数）、AdamW wd 1e-4、μ=0.25、α=0.01、β=0.0001、per-batch 10 步/epoch、1000 epochs、seed 42、final-epoch checkpoint；用时 **1,215.8 s**
- 冒烟：check_entry PASS（1 epoch，batch 1024；该冒烟 collision 0.784，Stage3 门禁在正式终点才判定），behavior_graph NOT_APPLICABLE
- 训练终点：loss 0.086463、recon **1.175e-4**、quant 0.029833、CF 5.575568、div 7.569740、raw_unique **9,440/9,922**、**collision 0.048579**
- 逐层占用：**[55, 256, 256]**；perplexity 18.97 / 237.95 / 247.74；`O_pi` 0.07610 / 0.79756 / 0.90978；`K_eff` **13.140 / 1.254 / 1.099**（L3 1.099 接近 1.1 阈值）
- 导出闸门：trainer 原始 SID sha `70d516c8…` 与 checkpoint 重导出在 **64** 个商品上不同（`differing_items=64`，`tokens_match=true`），`export_check --rewrite` 以 checkpoint 重写；最终 SID sha **`846fe28c25cc…`**，Stage3 全程引用该 SID
- Checkpoint sha256：`67a2326f…`；重载 `differing_items=0`
- 分层指标（`results/stage2_RQ-VAE/TIGER_2018_letter5_rq/stage2_metrics/846fe28c….json`，Stage3 读分前写入）：L1 Hard ER **4.4691**；L1 正/负前缀命中 **0.36602 / 0.08190**；不同 L2 前缀 **3,297**；三码 **9,441**；L3 Collision **0.048478**；L3 Refinement Gain **2.35865 bits**；熵 L1/L2/L3 4.246/10.805/13.164
- 输入 SHA：train `813b24be…`；valid `c6d90d58…`

## Stage3（150 epochs，单次）

- Generation：`Dec-07-2026_21-58-25`；variant `TIGER_2018_letter5_rq`
- Trainer SHA-256：`83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf`（仓库现行受保护 trainer；Issue 原冻结 `a0780aa6…` 已被现行 trainer 取代，如实记录）
- 实际单卡配置：batch 1024 / infer 512（Issue 原冻结 4096 / 512；单卡分支取 1024，如实记录偏差）；150 epochs、seed 42、beam 20、`NO_EVAL=True`、`SKIP_TEST=False`；约 28 min
- 指标（n=24,772）：R@5 **0.0593411917**（1,470 hits）、R@10 **0.0687873405**（**1,704 hits**）、NDCG@5 **0.0505963096**、NDCG@10 **0.0536496770**
- 与旧版并列：

| 版本 | generation | R@10 | 相对 v2 |
|---|---|---|---|
| v1 #680 | `Dec-06-2026_02-06-01` | 0.0782334900 | v2 **−0.0094461（−12.07%）** |
| v1 #679 | `Dec-06-2026_01-15-27` | 0.0697561800 | v2 **−0.0009688（−1.39%）** |
| **v2（#825）** | `Dec-07-2026_21-58-25` | **0.0687873405** | — |

- 过 §25 采纳线 0.065；但低于 #680 与 #679 两次 v1 运行，属**如实记录的负结果**（不调参、不重跑）。
- 门禁：`sid_quality` allow（collision 0.04848 < 0.40；quant_error 0.672、effective_rank 6.73 为诊断，warning 记录）；frozen protocol PASS
- in-test trace：`decode_trace.npz` sha256 `7e3a5053f1f1595882ef0d726a00b1f5bcb9e9e6df9367802c6da1896ab8b86f`，24,772 行，`rank_mismatches=0`；`decode_trace_table.csv` sha256 `f3e06c6a02c0c798f24efae9ab5b0b43b14d228215b892cc51a0560a77a1317c`；predictions 24,772 行
- Stage3 checkpoint sha256：`894b7b1bcccda2ba0e04b3fa63bcea6a6edd8b5212f9820a6b19758c282d266f`

## Stage4 与 R2

- `stage4_audit`（arm + generation）：**PASS 1 / INCOMPLETE 0 / FAIL 0**，`archive_ready=1`；报告 `results/research/stage4/audits/audit_20261207T112339Z.json`
- R2：**`r2:genrec/424/`**；六件套齐全（Stage2 源码 `TIGER_2018_letter5_rq/` + `stage2_source.tar.gz`、`item_sids.json`、`rqvae_best.pth`、`recall.json`、`decode_trace.npz`、`decode_trace_table.csv`），共 51 个文件
- 账本：`results/research/issue139/r2_ledger.json` 新增编号 **424**，key 含 SID sha `846fe28c…` 与 generation；逐文件 SHA-256 已记录

## 说明

- 只跑一次 v2 Stage2 与一次 Stage3；无调参、无多种子、无消融。旧版 #679/#680 是独立历史运行。
- v2 的 Stage2 质量（collision 0.0486）优于旧版（0.0934），但 Stage3 R@10 低于两次 v1；这是按官方 α/β、无 scheduler、per-batch 对齐后的真实结果，不据此反向修改机制或权重。
- 未修改冻结 Stage3 超参、机制或 Stage2 源码。
