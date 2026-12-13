v59c 实现 + 离线预检完成(禁训):

- **D1 修复**:独立 KMeans centers 经 Hungarian 映射到 Phase 1 L1 codebook 索引;置换 256 项唯一;fit 最近邻一致率 `0.129630`,随机 `0.003906`。
- **D2 修复**:`eta = median|nonzero delta_dist| / median|nonzero delta_cut| = 0.0676875`;改派 `38/1,026=0.037037`,进入 `[0.03,0.10]` 窗口。
- **D3 修复**:`c=exp(clip(z,-3,3))` 带符号;`rho(c,degree)=0.051238 <=0.3`;hard gate 通过;度匹配对照 `28` 个不同 moved set(非 600/600 恒等)。
- 观测:cut `3,874.618947 -> 3,866.127604`,reduction `0.002192`;global max `0.018031`,degree max `0.004948`;advantage `-0.015840`;pooled `p=0.784346`;moved Jaccard `1.0`。
- gate:窗口/非退化通过;advantage、p、Jaccard 失败 → **PREFIX_CHANNEL_CLOSED**。
- 全树 **75 passed**;pairswap **11 passed**;target 逐位未动;L2/L3 逐位不变;无 Stage2/SID/Stage3/Stage4/R2/training/tuning。
