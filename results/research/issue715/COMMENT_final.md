## #715 SignedGeodesicRecipRQ v2 — 曲率已真实学习，科学结果为负

**实现缺陷已修复**：#710 的 `c_grad` 在首个激活 batch 后归零，是因为距离读取了
`float(c.detach())`。v2 改用非零初始化与平方测地损失，并在全部 500 个激活 epoch
上记录到非零 `c_grad`。

### 机制激活（Stage2）

- run：`stage2_845268a3e2e749958b4f7bb1bc067771`，1000/1000，四卡，seed 42，exit 0。
- `c`：初始 **-0.1** → 最终 **+0.0864860**；epoch 575 穿过 0。
- `c_grad`：**500/500** 激活 epoch 非零（min 1.82e-6，max 0.5841，median 0.0637）；
  `c_grad_zero_active_epochs=0`。
- 分支调用：负曲率 **888** 次（epoch 501–574，74 个 epoch），正曲率 **5,112** 次，
  零分支 **0** 次。官方运行确实调用了双曲分支。
- SID：`53c919c9…`；L3 collision 0.0546261；`l1_hard_er` 7.167609；
  entropy 6.4831/11.4029/13.1432；occupancy 196/231/256；quant error 0.5666
  （诊断告警，非门槛）。

### Stage3（官方）

| 指标 | 值 |
|---|---:|
| hits | **2,115 / 24,772** |
| R@10 | **0.0853786533** |
| vs S(recip)=2,162 | **−47** |
| vs frozen baseline 2,132 | **−17** |
| vs base_rq 2,093 | **+22** |
| vs R2 163 (2,550) | **−435** |
| vs R2 123 (2,566) | **−451** |

配对行级互换：baseline 367 gained / 384 lost；base_rq 723 / 701；
R2 163 302 / 737；R2 123 512 / 963。

### 审计与归档

- Stage4 `audit_20261206T005028Z`：**PASS**，`archive_ready=true`，`issues=[]`。
- R2：**`r2:genrec/375/`**，50 files，六件套齐全。

### 判定

- H1（signed curvature 超过 2,162）：**REFUTED**（机制已真实激活，但 2,115 < 2,162）。
- H0（recip 仍低于门槛）：**SUPPORTED**。
- H2（#710 detach 缺陷）：**RESOLVED**。
- H3（平方测地距离 + c_init=-0.1 保持可学）：**SUPPORTED**。
- H4（单次 run 的 c 终点为正）：**INCONCLUSIVE**，仅作观察。

按 issue #715 §7 的“c 正常学习但 <2,162”分支：记录负结果并关闭；不调参、不重跑、
不多 seed、不做消融。证据：`results/research/issue715/`；提交 `d3eea0b96e`。
