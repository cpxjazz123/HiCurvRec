# Issue #903 VERDICT — K_geo v29 第二段全链实跑(graphwedge,锁定 5d20730d4e)

## 判定

**第一段机制实施 PASS,第二阶段全链 `FAIL`(Stage3 `hits@10 = 2,402` < `2,451`)。**
`0.5·log((1+τ)/(r+τ))`(τ=0.1)高分辨对数测地比值核**未被采纳**:相对 v28(`2,573`)-171、
相对 v27(`2,537`)-135、相对基线 `2,451` -49;`v28` 仍是 graphwedge 系列最好成绩。
该负结果与 #815 的诊断一致方向:**扩大核动态范围**并未把前缀富集度转成更稳的 L1 存活,
反而显著恶化 L1 首失(12,512 vs v28 11,795)。

## 验收对账(issue 原文 C1–C6)

| # | 要求 | 结果 |
|---|---|---|
| C1 | 目标坐标生成 + 核权审计 | `build_target_v29.py` 成功;target `e01c8b9b…`/digest `476ad896…`,valid 9,913;`kernel_min=0.4624,q50=1.0,q75=1.2635,max=2.2723,mean=1.0285,enhanced=damped=0.5`;`TARGET_AUDIT.json` |
| C2 | Stage2 4 卡全链 | run `stage2_27fcb23a43a942c9bc511ce07b433a7a`;world=4、per-rank 1024、grad accum 1、global 4096、1000 epochs、seed 42、KMeans 42;wall 47.76 s;smoke `PASS`(collision 0.0842);四 rank 输出合并在 `train_migrated.log`(每行四 rank 重复) |
| C3 | SID 准入 | `allow=true`;collision `0.038097`、quant `0.108664`、effective rank `9.1305`(仅告警);`SID_ADMISSION.json` |
| C4 | Stage3 4 卡 150 epochs | gen `Dec-08-2026_10-12-42`;world=4、batch 1024/process/global 4096、150 epochs、seed 42、beam 20;`stage3_checkpoint_sha256=b87e611e…`、`archive_binding_sha256=f622092c…`;in-test trace + 4 shards + manifest + table;`rank_mismatches=0` |
| C5 | Stage4 + R2 | audit `PASS`、`archive_ready=true`、`issues=[]`(`audit_20261207T233112Z.json`);R2 `r2:genrec/441/`,52 文件,six-piece 齐全且 item_sids/ckpt/trace/table sha 与本地一致 |
| C6 | 对照报告 | `STAGE4_COMPARE.json`:同 24,772 行 Recall@10、配对差与行级互换、L1/L2/L3/full 首失、条件 L2|L1 与 L3|L2、`er`、逐层零命中 |

## 关键数字

- Stage2 SID:sha `896ee096…`;L1/L2/L3 hard ER `0.9758/0.3454/0.03810`;占用 `240/255/256`;
  `l1_hard_er = 17.7104`;P/N `0.111012/0.006268`;conditional enrichment `2.5208` bits;gain `0.8308` bits。
- Stage3:`hits@10 2,402 / 24,772`(R@10 `0.096964`、R@5 `0.077507`、nDCG@10 `0.071648`);
  首失 L1 `12,512` / L2 `7,904` / L3 `1,195` / full `759`;条件 `L2|L1 0.3553`、`L3|L2 0.7257`;
  零命中 `0.5051/0.8242/0.8724/0.9030`。
- 配对:v29 vs v28 `-171`(gain 344 / lost 515);vs v27 `-135`(355/490);vs 2451 `-49`(399/448)。

## 结论

- v29 的 L1 层显著恶化(零命中 0.5051 vs v28 0.4761;首失 12,512 vs 11,795),L2/L3/full 层反而略好,
  说明对数测地比值核把质量推向了深层分辨、牺牲了首层存活;`hits@10` 由 L1 主导。
- 按 §19g 单次运行定论,不再对 v29 调参或换种子。
- 附带观察(记录,不作结论):v29 的 `l1_hard_er` 17.710 低于 v27/v28 的 20.336/20.561,说明 `er` 与
  Recall@10 不是单调关系,继续支持"行为类诊断只记录、不设门槛"。
