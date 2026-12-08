## #925 完成(记录)— K_geo v35 单卡 Stage2/3/4:1,905 hits;L1 守卫判 COLLAPSE(容量盲,已记录缺陷)

**Stage2(单卡,global 4096):** run `stage2_3acc6750bc3543ae8ad4a98787f2dfeb`,
`world_size=1`,micro-batch 1024,grad accum 4,1000 epochs,seed 42;日志
`accumulation_steps=4 global_batch=4096`。SID `c7e87bb2…`;碰撞
`0.975005 / 0.314957 / 0.033259`;占用 `248/255/256`;`l1_hard_er=17.0712`;
entropy `7.595096 / 12.460556 / 13.200172` bits;核权
`0.58617 / 1.65089 / 1.70413 / 1.62244`,范围 `2.907×`,`K<1=1.304%`。

**L1 守卫:** `L1_collision=0.975005>0.5` → **COLLAPSE**,不计入机制结果。
**但这是容量下限:** `1−248/9922=0.975005`;健康 v28(#901,2,573)的 L1 为
`0.975207=1−246/9922`,同样 >0.5。阈值 0.5 对 256 码/9,922 商品是容量盲的,
不是 v35 坍缩到单一 L1 码的证据(D1)。Stage3 按 Issue 允许继续跑,仅作记录。

**Stage3(单卡,150 epochs,beam 20,同轮 trace):**
`test_R@10=0.0769013` → **1,905/24,772**;R@5 `0.0629743`;`rank_mismatches=0`;
checkpoint sha `3bc68a97…`;首失 L1/L2/L3/full `14,851/6,851/665/500`;
条件 `L2|L1=0.309445`、`L3|L2=0.783388`;零命中 `0.5995/0.8761/0.9029/0.9231`。
配对:vs #501 −546(gained 502/lost 1048)、vs R2 163 −645、vs R2 123 −661、
vs base_rq −188;v28/#579/#604 仅总数对照 2,573/2,610/2,611。
SID 准入 `allow=true`(L3 0.0333、quant 0.0991、rank 8.07 warning)。

**Stage4:** `verdict=PASS`,`archive_ready=true`,`issues=[]`。
**R2:** `r2:genrec/447/`(56 文件)。

**判定:** L1 守卫判 COLLAPSE → 不进入机制判定,v36 需先修正/解决稳定性判定;
即便忽略守卫,`1,905 ≤ 2,573` 也是负结果。
**缺陷:** D1 守卫容量盲;D2 `completion_receipt.world_size=4` vs trainer `1`(仅报告字段)。
