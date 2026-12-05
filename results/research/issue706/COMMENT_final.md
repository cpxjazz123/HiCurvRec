## #706 MagneticCurvRQ — active, still below S(ffl)

**官方结果：2,328 / 24,772 hits（R@10 = 0.0939770709）**，距 `S(ffl)=2,354`
**−26**；高于 `baseline_ref=2,324` **+4**、#683 2,321 **+7**，低于 R2 163/123
（−222 / −238）。

### 机制激活
- `alpha` 初值 0 → 末值 **0.5657051**；`c` 初值 0 → 末值 **0.2960963**；
  `theta_alpha`、`theta_c` 梯度有限非零，`c_max=0.5`、`q=0.25` 固定。
- `alpha=0` 时目标与 T0 逐位相等；`q=0` 实部块对齐对称 Laplacian；
  Hermitian 谱、同度反向图区分、5 个变异检出均通过。
- 4-rank gloo smoke：`DDP_OK world=4`；Stage2 graph loss 稳定（max 4.51e-4）。
- 一次实现故障（零范数行使 `c` 梯度 NaN）已修复并留测试，见 `RUN_LOG.md`。

### 训练与产物
- Stage2 `stage2_4a5c05dcae4543b0921a17ee1076bef8`：1000/1000 四卡，
  SID `55056a6b…`，L3 collision 0.0857690，`l1_hard_er` 12.02861，
  occupancy 237/256/256，effective rank 6.429。
- Stage3 `Dec-06-2026_10-36-09`：150/150，beam 20。
- Stage4 `audit_20261205T234512Z`：PASS，archive_ready=true，issues=[]。
- R2：**`r2:genrec/373/`**（50 files，六件套）。

### 判定
机制已激活但未达 `S(ffl)=2,354`：记录负结果并关闭。H1 refuted，H0 supported；
不调参、不重跑。证据：`results/research/issue706/`；提交见关闭评论。
