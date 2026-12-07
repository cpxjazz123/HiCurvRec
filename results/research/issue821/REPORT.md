# Issue #821 — MME-SID v2 对齐版完整 Stage2/Stage3

## 固定身份

- ARM / 树：`stage2_RQ-VAE/reproduce/TIGER_2018_mmesid_rq`
- 候选提交：`5bf6b3499eb93a86f5d9b7cf623e154711b0cb87`；审计 source digest `d600b76d9666…`；框架 smoke digest `a7866c3dbaac…`
- 配置 SHA-256：`610c8e11793264fc7e3151322f5b3cd387f42e3177467c89d84a93a40eb05b5d`
- 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_mmesid_rq/alignment/5bf6b3499eb9__610c8e117932__issue819.json`（`ALIGNED`，7/7 behaviors）
- 运行模式：本机仅 1 张可见 A100-40GB，Stage2/Stage3 均走单卡分支（`world_size=1`）；如实记录，未把四卡配方缩成单卡后声称四卡。

## Stage2（1000 epochs，单次）

- Run ID：`stage2_858188a746d843898dd6fd7946a2e4df`；固定工作区 `results/stage2_RQ-VAE/_runs/stage2_858188a746d843898dd6fd7946a2e4df/TIGER_2018_mmesid_rq/`
- 合同：batch 1024、LR 2e-4、AdamW wd 1e-4、BETA 0.01、per-batch 更新 10 步/epoch、1000 epochs、seed 42、final-epoch checkpoint；用时 **314 s**
- 冒烟：check_entry PASS（1 epoch，collision 0.037291，levels 256/256/255），behavior_graph NOT_APPLICABLE
- 训练终点：loss 0.086676、recon 0.004158、align 3.663783、raw_unique 9,692/9,922、**collision 0.023181**
- 逐层占用：**[201, 224, 256]**；perplexity 167.72 / 141.29 / 246.30；`O_pi` 0.96511 / 0.99434 / 0.99834；`K_eff` **1.03615 / 1.00569 / 1.00167**
- 协同分支：占用 [53, 221, 246]，`K_eff` 3.426 / 1.658 / 1.159
- 导出闸门：trainer 原始 SID sha `5cb5cd6b…` 与 checkpoint 重导出在 **64** 个商品上不同（`differing_items=64`，`tokens_match=true`），`export_check --rewrite` 以 checkpoint 重写 `item_sids.json`；最终 SID sha **`31a089170524…`**，Stage3 全程引用该 SID
- Checkpoint sha256：`0c1a064c8f16c943c0aa45bc8998686111682ecd6cdc27a768971cd692403b61`；重载 `differing_items=0`
- 分层指标（`results/stage2_RQ-VAE/TIGER_2018_mmesid_rq/stage2_metrics/31a08917….json`，Stage3 读分前写入）：L1 Hard ER 10.0437；L1 正/负前缀命中 0.069352 / 0.006905；不同 L2 前缀 6,767；三码 9,693；L3 Collision **0.023080**；L3 Refinement Gain **0.724346 bits**；熵 L1/L2/L3 7.390/12.500/13.224；有效样本来自 valid 24,772 行（train pairs 131,837）
- 输入 SHA：train `813b24be…`；valid `c6d90d58…`

## Stage3（150 epochs，单次）

- Generation：`Dec-07-2026_20-39-08`；variant `TIGER_2018_mmesid_rq`
- Trainer SHA-256：`83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf`（仓库现行受保护 trainer；Issue 原冻结 `a0780aa6…` 已被现行 trainer 取代，如实记录）
- 实际单卡配置：batch 1024 / infer 512（Issue 原冻结 4096 / 512；单卡分支取 1024，如实记录偏差）；150 epochs、seed 42、beam 20、`NO_EVAL=True`、`SKIP_TEST=False`；用时约 28 min（训练 21:03:30 结束，test 21:03:56）
- 指标（n=24,772）：R@5 **0.0737526239**、R@10 **0.0883255288**、NDCG@5 **0.0643556783**、NDCG@10 **0.0690159445**；hits@10 = **2,188**
- 对照 v1（#801，Stage3 同上代际）：R@10 `0.0781527531` → **+0.0101728（+13.02% 相对）**；过 §25 采纳线 0.065
- 门禁：`sid_quality` allow（collision 0.0231 < 0.40；quant_error 0.535、effective_rank 6.00 为诊断，warning 记录）；frozen protocol PASS
- in-test trace：`decode_trace.npz` sha256 `5c9ea09dee51f10f67af918ea9c9e499a2f946ea587d0760136d93d42d8849cf`，24,772 行，`rank_mismatches=0`；`decode_trace_table.csv` sha256 `cf3caf8390dac8a4a64b8ea075dbdf7e0f0b165263e6754898fec165a220fbaf`；shard `rank0.npz` sha256 `92730496…`；predictions 24,772 行
- Stage3 checkpoint sha256：`5cc48d4fde227008d1bcaea382dfc8239acdfc1d0f16d87ad87e5d245ca6f0d0`

## Stage4 与 R2

- `stage4_audit`（arm + generation）：**PASS 1 / INCOMPLETE 0 / FAIL 0**，`archive_ready=1`；报告 `results/research/stage4/audits/audit_20261207T100603Z.json`（`latest.json` 同步）
- R2：**`r2:genrec/423/`**；六件套齐全（Stage2 源码 `TIGER_2018_mmesid_rq/` + `stage2_source.tar.gz`、`item_sids.json`、`rqvae_best.pth`、`recall.json`、`decode_trace.npz`、`decode_trace_table.csv`），另含 `archive_binding.json` / `export_manifest.json` / config；共 43 个文件
- 账本：`results/research/issue139/r2_ledger.json` 新增编号 **423**，key 含 SID sha `31a08917…` 与 generation；逐文件 SHA-256 已记录

## 说明

- 本 Issue 只跑 **一次** v2 Stage2 与 **一次** Stage3；无调参、无多种子、无消融。旧 v1 运行（`stage2_d15cd883…` / generation `Dec-07-2026_15-10-14`）是独立历史，不计入本轮。
- 100-epoch 哨兵曾给出 `K_eff ≤ 1.1` 的过平滑 warning；1000-epoch 正式训练终点 `K_eff` 1.002–1.036、collision 0.023，warning 未演化为 Stage3 门禁失败，但按规则保留在证据中。
- 未修改冻结 Stage3 超参、机制或 Stage2 源码。
