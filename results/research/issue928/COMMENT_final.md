## #928 完成 — graphm4 K_geo v28 单卡 Stage2/3/4:负结果(1,824 hits;容量守卫 OK)

**Stage2(单卡,global 4096):** run `stage2_27f7be7865c343f4bcc3ca7acb4c777f`,
`world_size=1`,micro-batch 1024,grad accum 4,1000 epochs,seed 42;日志
`accumulation_steps=4 global_batch=4096`。SID `4a9fe8ba…`;碰撞
`0.974904 / 0.357085 / 0.042834`;L1 unique `249`;占用 `249/255/256`;
`l1_hard_er=15.295284`;entropy `7.592156 / 12.312512 / 13.178642`;核权
`0.792879/1.000000/1.252257/1.015103`,范围 `1.579×`,`K<1=0.5`。

**容量守卫:** `L1_norm=0.02734 < 0.5`、`L1_unique=249 ≥ 128` → **OK**,
`counts_for_mechanism=true`(D1 修复后不再误判)。

**Stage3(单卡,150 epochs,beam 20,同轮 trace):**
`test_R@10=0.0736315` → **1,824 / 24,772**;R@5 `0.0623284`;`rank_mismatches=0`;
checkpoint sha `6743387e…`;首失 L1/L2/L3/full `15,064/6,706/701/477`;
条件 `L2|L1=0.309230`、`L3|L2=0.766489`;零命中 `0.6081/0.8788/0.9071/0.9264`。
配对:vs baseline `−482`(gained 489/lost 971)、vs v20 `−548`、vs base_rq `−269`、
vs R2 163 `−726`、vs R2 123 `−742`;`#663` 仅总数 `−580`。
SID 准入 `allow=true`(L3 0.0428、quant 0.0786、rank 7.95)。

**Stage4:** `verdict=PASS`,`archive_ready=true`,`issues=[]`。
**R2:** `r2:genrec/448/`(58 文件)。

**判定:** 守卫 OK,但 `1,824 ≤ 2,372` → 按 Issue 规则记录**负结果/无提升**,
下一步分析 graphm4 的 v28 迁移问题;不记为迁移成功。
**缺陷:** D2 `completion_receipt.world_size=4` vs trainer `1`(仅报告字段)。
