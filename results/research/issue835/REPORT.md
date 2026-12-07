# Issue #835 — DRQ-VAE+CL v2 完整 Stage2 + Stage3(单次、单种子、冻结协议)

## 执行身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq` |
| 候选提交 | `4ed7404f66e1bdb43b4c75de896daa1ae136e90a` |
| 配置 SHA-256 | `e73512ec3db9d4a46c6734d57c42831416cc1723b938f385379eee06def866d3` |
| 对齐证据 | `.../TIGER_2018_drqcl_rq/alignment/4ed7404f66e1...__e73512ec3db9__issue833.json`(v2 ALIGNED,10/10) |
| Stage2 run_id | `stage2_66c716ed7e5942458489c8efca7191cf` |
| Stage2 SID(trainer) | `sids_for_hgrec.npy`;框架重导出 `item_sids.json` sha256 `6a6d975ba6faa1ae228bc514d52dcb79210824930b912a97e1814223cc192987` |
| Stage2 checkpoint | `rqvae_best.pth` sha256 `bae9611e7eceeb02ee6bcf0622360ae345a7dfb7c3f3e5eeddfcf66cf9b18f66` |
| Stage3 generation | `results/stage3_T5Train/TIGER_2018_drqcl_rq/logs/Amazon_2018_Instruments/Dec-08-2026_00-43-53` |
| Stage3 trainer SHA-256 | `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf` |
| Stage3 checkpoint SHA-256 | `f1cb193229fd3dfc487c111f17ed41800a5dfc704686eaf09b71025228866ab1` |

固定配置:`EPOCHS=1000`、`SCHEDULE_EPOCHS=1000`、`BATCH_SIZE_PER_RANK=4096`、`LR=1e-3`、`WARMUP_EPOCHS=50`、AdamW、per-batch 更新、33 对 batch/epoch(含 764 对尾部)、码本 `(256,256,256)`、`LAMBDA=0.3`、`TEMPERATURE=0.1`、`σ²=Var(Z)`、`SEED=42`。

## Stage2(1000 epoch,单次正式运行,2323.8 s)

| 指标 | 值 |
|---|---|
| 最终碰撞率(trainer 表) | **0.090204**(raw unique 9027/9922) |
| Stage3 读取的 SID | 框架按 checkpoint 重导出(`original_differing_items=7`),L3 collision **0.090103** |
| 分层占用 | **256 / 256 / 256** |
| post-refit 诊断 | perplexity **76.52 / 96.55 / 117.02**;`O_π` **0.1815 / 0.1578 / 0.1215**;`K_eff` **5.510 / 6.337 / 8.232**;`σ²` 1.513e-3 / 9.139e-4 / 6.334e-4 |
| refit 前 epoch 1000 诊断 | collision 0.195324;active 222/185/177;`K_eff` 1.323/1.770/1.613(初始码本与训练后 latent 失配,由 refit 修正) |
| 终态 loss | recon **0.040672**,raw InfoNCE **5.69842**,lr 0 |
| checkpoint 重载 | 与 trainer 导出一致 **0/9922**;与 Stage3 SID 差 7 项(默认 matmul 精度,manifest 已记);raw collision 0.090204 = reported |
| 分层指标(§63) | L1 Hard ER **6.59647**;L1 正前缀命中率 0.11828;不同 L2 前缀 4632;不同三码 9028;L3 Refinement Gain **1.66906 bit**;prefix entropy 6.2576 / 11.3796 / 13.0486 bit |

## Stage3(150 epoch,冻结协议,in-test trace)

实际协议:单卡 `world_size=1`、per-process `batch_size=1024`(global 1024)、`infer_size=512`、150 epochs、seed 42、beam 20、`NO_EVAL=True`、`SKIP_TEST=False`、`torch.compile`。与 Issue 模板差异如实记录:trainer SHA `83618216…`(非 `a0780aa6…`),单卡 batch **1024**(非 4096),其余冻结超参一致。

| 指标 | DRQ-VAE+CL v2(本次) | 旧 v1(#807) |
|---|---|---|
| test_R@5 | 0.049855 | — |
| **test_R@10** | **0.060350** | **0.070039** |
| test_NDCG@5 | 0.042910 | — |
| test_NDCG@10 | 0.046287 | — |
| Stage2 L3 collision | 0.090103 | — |
| n_eval | 24772 | 24772 |

v2 的 `test_R@10 = 0.06035`,**低于 §25 的 0.065 采纳门槛,也低于 v1 的 0.070039**,记录为负结果。

## in-test decode trace(`RECORD_DECODE_TRACE=True`,final test 同轮)

| 项 | 值 |
|---|---|
| `decode_trace.npz` | 24772 行,sha256 `a54067c3a896628c796a33b4d5cd3f6eb0e172dd1254851ba4c2db5de251d1f7` |
| manifest | world_size=1、batch 1024、global 1024、epochs 150、seed 42、beam 20 |
| `decode_trace_table.csv` | 24772 行,含 checkpoint/SID SHA 列 |
| `rank_mismatches` | **0** |
| 轨迹统计 | `sid_in_final` 0.07194;L1 rank 中位数 23;stage_share step1/2/3 = 0.531 / 0.371 / 0.023 |

## 归档与审计

- Stage4 audit: `results/research/stage4/audits/audit_20261207T140814Z.json` → **PASS**,`archive_ready=true`。
- R2:`r2:genrec/430/`,44 文件,六件套齐全;逐文件 SHA-256 见 `results/research/issue139/r2_ledger.json`。

## 结论

- v2 的 per-batch + 全共现对 + Var(Z) 诊断在机制上对齐,但完整 Stage3 结果为 **0.060350**,未过 0.065 门槛且低于 v1。
- 与 100-epoch 哨兵(collision 0.063、K_eff 9.16)相比,1000-epoch 的 post-refit `K_eff` 降至 5.51/6.34/8.23、collision 升至 0.090——延长训练继续压缩连续 latent 的几何分离;`L_col` 类机制不在此臂,无法阻止。
- 按 §19g 不重跑、不调参、不换种子;本次单次运行即定论。
