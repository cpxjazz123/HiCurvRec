## #922 完成 — K_geo v33 单卡 Stage2/3/4:负结果(测试 R@10 = 0.07145,1,770 hits)

**Stage2(单卡,global 4096):** run `stage2_8ae879d80df245cc8005b8c305da05e8`,
`world_size=1`,micro-batch 1024,grad accum 4,1000 epochs,seed 42;日志
`accumulation_steps=4 global_batch=4096`。SID sha `2f38b01a…`;碰撞
`0.974602 / 0.344689 / 0.037896`;占用 `252/256/256`;`l1_hard_er=15.2712`;
entropy `7.582181 / 12.373233 / 13.187603` bits;核权
`1.149571 / 2.534526 / 6.282402 / 2.721824`,动态范围 `5.465×`,`K<1` 占比 `0.000`
(本轮只检验增强型分支)。SID 准入 `allow=true`(collision 0.0379、quant 0.0918、
effective rank 8.15 warning)。

**Stage3(单卡,150 epochs,beam 20,同轮 trace):**
`test_R@10 = 0.0714516` → **1,770 / 24,772** hits;R@5 `0.0595430`;
trace `rank_mismatches=0`;checkpoint sha `2ed0dede…`;首失
L1/L2/L3/full = `15,665 / 6,222 / 631 / 484`;条件 `L2|L1=0.316789`、
`L3|L2=0.781282`;零命中占比 `0.6324/0.8835/0.9090/0.9285`。
配对差(同 24,772 行):vs #501 `−681`(gained 426/lost 1107)、vs R2 163 `−780`、
vs R2 123 `−796`、vs base_rq `−323`;v28 `2,573`、`#579` `2,610`、`#604` `2,611`
无存量 trace,仅总数对照。

**Stage4:** `verdict=PASS`,`archive_ready=true`,`issues=[]`。
**R2:** 六件套已上传 `r2:genrec/446/`(54 个文件)。

**判定:** `1,770 ≤ 2,573` → 按 Issue 规则记录负结果/无提升,回到第一段设计 v34;
不锁定统一公式、不进入横向迁移。

**已记录缺陷:** `completion_receipt.json` 的 `world_size` 写作 `4`(框架取
`gpu_probe.required`),而 trainer 权威记录为 `world_size=1, single_card=true,
accum=4, global=4096`;属报告字段缺陷,不影响训练/产物,按“不得重复运行”未重跑。
