# Issue #905 VERDICT — K_geo v30 第二段全链实跑(graphwedge,锁定 45a7ad236f)

## 判定

**第一段机制实施 PASS,第二阶段全链 `PASS`(Stage3 `hits@10 = 2,515 > 2,451`)。**
v30 相对基线 +64、相对 v22 +18、相对 v29 +113;但仍低于 v27(`2,537`)-22 与 v28(`2,573`)-58,
**v28 仍是 graphwedge 系列最好成绩**。「稳峰强阻尼」按设计把 `l1_hard_er` 提到 21.477(该系列最高)、
L1 首失从 v29 的 12,512 收回到 12,019,但 L3 首失恶化(+116 vs v28)与条件 L3|L2 下降抵消了收益。

## 验收对账

| # | 要求 | 结果 |
|---|---|---|
| C1 | 目标坐标/核权核对 | sha `58fc9996…`、digest `a1f922d8…`、valid 9,913;kernel min 0.3441 / q50 1.0 / max 1.6813 / mean 0.94247;`TARGET_AUDIT.json` |
| C2 | Stage2 4 卡全链 | run `stage2_e44358ca9b66425f9af245ec46ddb58d`;world=4、per-rank 1024、grad accum 1、global 4096、1000 epochs、seed 42、KMeans 42;48.43 s;collision `0.038803`;`l1_hard_er 21.4772`;占用 242/256/256;P/N `0.126191/0.005876`;enrichment `2.4635` bits |
| C3 | SID 准入 | `allow=true`;collision `0.039206`、quant `0.126004`、effective rank `10.7292`(仅告警) |
| C4 | Stage3 4 卡 150 epochs | gen `Dec-08-2026_10-56-35`;world=4、batch 1024/process、global 4096、150 epochs、seed 42、beam 20;ckpt sha `5aefe1c3…`;in-test trace,`rank_mismatches=0` |
| C5 | Stage4 + R2 | audit `PASS`、`archive_ready=true`、`issues=[]`(`audit_20261208T000615Z.json`);R2 `r2:genrec/442/`,52 文件,six-piece 齐全且 item_sids/ckpt/trace/table sha 与本地一致 |
| C6 | 对照报告 | `STAGE4_COMPARE.json`:同 24,772 行,配对差/行级互换、首失、条件、`er`、零命中 |

## 关键数字

- Stage3:`hits@10 2,515 / 24,772`(R@10 `0.101526`、R@5 `0.081544`、nDCG@10 `0.075576`);
  首失 L1 `12,019` / L2 `8,030` / L3 `1,449` / full `759`;条件 `L2|L1 0.3703`、`L3|L2 0.6932`;
  零命中 `0.4852/0.8093/0.8678/0.8985`。
- 配对:v30 vs v28 `-58`(384/442)、vs v27 `-22`(421/443)、vs v29 `+113`(482/369)、vs 2451 `+64`(493/429)。

## 结论

- `PASS` 门槛(2,451)已过,但未超过 v27/v28;v30 的「稳峰强阻尼」只在 L1/`er` 上体现收益
  (`er 21.477` 为该系列最高,L1 首失 12,019 优于 v29),却不敌 v28 的 L2/L3 平衡(条件 L3|L2 0.7168 vs 0.6932)。
- 按 §19g 单次运行定论,不再对 v30 调参或换种子;v28(`2,573`)仍是该系列最优。
