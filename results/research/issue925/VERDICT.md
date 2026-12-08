# Issue #925 VERDICT — K_geo v35 单卡完整运行

## 判定(按 Issue 字面规则)

**L1 守卫判 `COLLAPSE`(L1_collision `0.975005 > 0.5`)→ 不计入机制结果。**
Stage2/Stage3/Stage4/R2 已全部完成,但本 run 只作记录;不进入“追平 #579/高于 v28”的
机制判定。v36 需先解决(或修正)稳定性判定。

## 关键事实

- Stage2:SID `c7e87bb2…`;碰撞 `0.975005 / 0.314957 / 0.033259`;占用 `248/255/256`;
  `l1_hard_er=17.0712`;`K` 分布同 #924(`0.58617/1.65089/1.70413/1.62244`,范围 `2.907×`,
  `K<1=1.304%`)。
- **守卫标定缺陷(D1):** `0.975005 = 1 − 248/9922` 是 256 码 / 9,922 商品占用下的容量下限;
  健康 v28(#901,2,573)的 L1 `0.975207 = 1 − 246/9922`,同样 >0.5。阈值 0.5 是容量盲的,
  会把健康基线也标成 collapse;因此该 COLLAPSE 不是“v35 坍缩到单一 L1 码”的证据。
- 流程缺陷(D2):`completion_receipt.json` 的 `world_size=4`,而 trainer 权威记录
  `world_size=1, accum=4, global=4096`;报告字段,不影响训练。

## 验收对账

| # | 要求 | 结果 |
|---|---|---|
| C1 | 单卡 global 4096 | PASS(日志 `accumulation_steps=4 global_batch=4096`) |
| C2 | SID/碰撞/占用/P/N/er/entropy/核权 | PASS |
| C3 | L1 守卫 | **COLLAPSE(按字面)**;容量盲缺陷已记录 |
| C4 | SID 准入 | PASS(`allow=true`;L3 0.0333;quant 0.0991;rank 8.07 warning) |
| C5 | Stage3 单卡 | PASS(150 epochs,beam 20,rank_mismatches=0;1,905 hits,记录用途) |
| C6 | Stage4 / R2 | PASS(`archive_ready=true`,`r2:genrec/447/`,56 文件) |
| C7 | 报告 | PASS(配对差/互换/首失/条件/零命中/核权/守卫齐全) |
| C8 | 禁止项 | 未改核心机制;无双核/模体分支/`#604`;无重复运行 |
