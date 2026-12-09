## #971 完成:REFUTED(目标谱秩未改善,按指令不进入第二段)

- 从冻结 `graphcoord/TIGER_2018_graphffl_rq` 逐文件复制(16 源 + 7 新增);`model/*.py`、`graphffl.py`、
  `graphcoord.py` 逐字节一致;未从 v37/v38/#683/v23/_archive/已关闭候选复制文件。
- 机制 `K_eff = 1 + 0.5·(K_geo − 1)`;target sha `dd3ffd03772805ad…`,valid/edges/asym
  `6,883 / 71,310 / 135,030`(阻尼把 74 对近等权边压成精确相等;结构边数未变,Issue 预期 135,104 为 v37 值)。
- 阻尼核 min/q50/max/mean `0.910172/0.974920/1.097503/0.982847`;
  与 Issue 的 min/max/mean 一致;Issue 的 q50 槽(`0.982847`)实际等于 mean,真 q50 为 `0.974920`。
- **effective rank `4.232544091`,低于 v37 的 `4.240253347`,
  未达 `>4.2402533`** → H1 证伪。
- 根因:秩坍塌来自**有向不对称**,不是核幅度:有向无权诊断 rank `4.245109`,
  冻结对称化 rank `31.100766`;阻尼把核拉向 1 反而使谱更集中(top1 `2054 → 2174`)。
- 其它验证:β=0/g=0 逐位等价冻结 builder;β=1 等价 v37;全量 **54 passed**、7/7 变异、CPU gloo
  `world=4`、单卡 CUDA、容量守卫 3 passed。
- **未启动 Stage2/SID/Stage3/Stage4**;按 Issue 正文"若未改善,记录并停止,不进入第二段"执行。
  下一步若继续 ffl,应改目标构造(对称化/有向融合),而不是核幅度。证据:`results/research/issue971/`。
