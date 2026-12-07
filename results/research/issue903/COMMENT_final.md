## #903 第二段全链完成 — v29 对数测地比值核

**判定:`FAIL`** — Stage3 `hits@10 = 2,402`(< 2,451 门槛;-49),并且低于 v27 `2,537` 与 v28 `2,573`;
**v28 仍是 graphwedge 系列最好成绩**。按 §19g 单次运行定论,不再调参或换种子。

| 阶段 | 结果 |
|---|---|
| 目标坐标 | sha `e01c8b9b…`,valid 9,913;kernel min 0.4624 / q50 1.0 / q75 1.2635 / max 2.2723 / mean 1.0285(enhanced=damped=0.5) |
| Stage2 | run `stage2_27fcb23a43a942c9bc511ce07b433a7a`;4 卡、per-rank 1024、grad accum 1、global 4096、1000 epochs、seed 42;47.76 s;collision 0.038198;`l1_hard_er 17.7104` |
| 准入 | `allow=true`;quant `0.108664`、effective rank `9.1305`(仅告警) |
| Stage3 | gen `Dec-08-2026_10-12-42`;4 卡、batch 1024/process、global 4096、150 epochs、seed 42、beam 20;ckpt sha `b87e611e…`;in-test trace,`rank_mismatches=0` |
| Stage4 | `PASS`,`archive_ready=true`,`issues=[]`(`audit_20261207T233112Z.json`) |
| R2 | `r2:genrec/441/`(52 文件,six-piece 齐全) |

**同 24,772 行对照**:v29 2,402(R@10 0.096964)/ v28 2,573(-171,344 得/515 失)/ v27 2,537(-135)/
v22 2,497(-95)/ baseline 2,451(-49)/ expert #604 2,611(-209)/ expert #579 2,610(-208)/
R2 163 2,550(-148)/ R2 123 2,566(-164)/ base_rq 2,093(+309)。

**逐层首失**:L1 12,512 / L2 7,904 / L3 1,195 / full 759;条件 `L2|L1 0.3553`、`L3|L2 0.7257`;
零命中 `L1 0.5051` / `L2 0.8242` / `L3 0.8724` / `full 0.9030`。
相对 v28,L1 首失恶化(+717)而 L2/L3/full 略好(-366/-138/-42),说明对数测地比值核
把质量推向深层分辨、牺牲首层存活;`hits@10` 由 L1 主导。负结果记录在案,`er`(17.710)与 Recall 不单调,
继续支持"行为诊断只记录、不作门槛"。

证据:`results/research/issue903/`(TARGET_AUDIT / STAGE2_METRICS / SID_ADMISSION / STAGE3_ANALYSIS /
STAGE4_COMPARE 与全部命令日志);锁定 SHA `5d20730d4e`,机制文件零改动。
