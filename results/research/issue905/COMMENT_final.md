## #905 第二段全链完成 — v30 稳峰强阻尼核

**判定:`PASS`** — Stage3 `hits@10 = 2,515`(> 2,451, +64);但低于 v27 `2,537`(-22)与 v28 `2,573`(-58),
**v28 仍是 graphwedge 系列最好成绩**。按 §19g 单次运行定论,不再调参或换种子。

| 阶段 | 结果 |
|---|---|
| 目标 | sha `58fc9996…`;kernel min 0.3441 / q50 1.0 / max 1.6813 / mean 0.94247 |
| Stage2 | run `stage2_e44358ca9b66425f9af245ec46ddb58d`;4 卡、per-rank 1024、grad accum 1、global 4096、1000 epochs、seed 42;48.43 s;collision 0.038803;`l1_hard_er 21.4772`(系列最高) |
| 准入 | `allow=true`;quant `0.126004`、effective rank `10.7292`(仅告警) |
| Stage3 | gen `Dec-08-2026_10-56-35`;4 卡、batch 1024/process、global 4096、150 epochs、seed 42、beam 20;ckpt sha `5aefe1c3…`;in-test trace,`rank_mismatches=0` |
| Stage4 | `PASS`,`archive_ready=true`,`issues=[]`(`audit_20261208T000615Z.json`) |
| R2 | `r2:genrec/442/`(52 文件,six-piece 齐全) |

**同 24,772 行对照**:v30 2,515(R@10 0.101526)/ v28 2,573(-58,384 得/442 失)/ v27 2,537(-22)/
v29 2,402(+113)/ v22 2,497(+18)/ baseline 2,451(+64)/ expert #604 2,611(-96)/ expert #579 2,610(-95)/
R2 163 2,550(-35)/ R2 123 2,566(-51)/ base_rq 2,093(+422)。

**逐层首失**:L1 12,019 / L2 8,030 / L3 1,449 / full 759;条件 `L2|L1 0.3703`、`L3|L2 0.6932`;
零命中 `L1 0.4852 / L2 0.8093 / L3 0.8678 / full 0.8985`。
「稳峰强阻尼」按设计把 L1 首失从 v29 的 12,512 收回到 12,019、`er` 提到 21.477(系列最高),
但 L3 首失与条件 L3|L2 弱于 v28,最终 -58 未超越。负结果与收益一并记录。

证据:`results/research/issue905/`(TARGET_AUDIT / STAGE2_METRICS / SID_ADMISSION / STAGE3_ANALYSIS /
STAGE4_COMPARE 与全部命令日志);锁定 SHA `45a7ad236f`,机制文件零改动。
