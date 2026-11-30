# #354 冻结清单

- INFRA_MODE: **FROZEN**；需要训练: **是**（每组 Stage2→Stage3 才能产生验收指标）。
- 固定协议与逐组交付要求已抄入 `results/research/issue354/RUN_LOG.md`；十组按正文顺序执行。
- 参照复用 base_rq（R2 119）/ dcb68899（R2 123），不重训；#353 独立不作参照。
- 执行策略：每组独立候选树 + 机制测试 + Stage2 + 闸门 + Stage3 + 配对/逐步分析 + 归档；十行总表汇总。
