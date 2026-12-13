v59b 实现 + 离线预检完成(禁训):

- **M1 修复**:严格单趟 lexicographic pair-swap,严格下降才接受,每个 item 至多移动 1 次;无 ICM/多趟/capacity。`passes=1`。
- **M2 修复**:Phase 1 encoder 冻结;在 first-occurrence fit split(1,026 items)上拟合独立 KMeans(256, seed 42),在 disjoint eval split(1,026)评估;不使用 Phase 1 L1 桶构造质心。
- 观测:cut `946.880647 -> 953.715148`(reduction `-0.007218`);改派 `150/1,026=0.146199`;`eta=0.023657`。
- 控制(3 seeds × 200/scheme):global max `0.003867`,degree max `-0.003557`;advantage `-0.011084`;pooled `p=0.726062`;moved Jaccard global/degree 均 `1.0`。
- 四项 gate 全部失败 → **PREFIX_CHANNEL_CLOSED**;按 Issue 三分支关闭 Forman/L1 前缀通道。
- 测试:全树 **71 passed**;pairswap **7 passed**;无 Stage2/SID/Stage3/Stage4/R2/training/tuning。
