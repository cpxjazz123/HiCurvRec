## 结论:#513 全链完成 —— 双端 Gyro-Linear 消除了自抵消并精确零退化,但曲率仍衰减到 ~3e-6,比 graphm3 低 212 命中

单次正式运行,无重跑、无多种子、无消融(§19g)。第一次 Stage2 派发因 rank-0 诊断前向触发 VQ 层 all-reduce 死锁(无 SID),修复并补回归测试后重跑,该次为唯一正式运行。

### 链路状态

| 段 | 结果 |
|---|---|
| 实现 | `stage2_RQ-VAE/TIGER_2018_graphm3_gyrocurv_rq`;新增 `gyrocurv.py`(有符号测地超平面距离/GyroLinear/CurvBank)、`gyro_reference.py`、`sign_probe.py` 与两组测试;仅改写 `model/model.py`(解码器首层)与 `train_rqvae.py`;VQ/KMeans 逐字节未动 |
| 单测/变异/烟雾 | 53 passed;冷路径与 `F.linear` 逐比特等价且全栈值/梯度等于 graphm3;`a(0)==0.0`;三分支连续且 `∂d/∂c(0)` 匹配 `-(1/6)r³μ(1-μ²)`;重尾/零/共线 `c=±0.49` 有限且 `sqrt|c|r_eff<1.12`;变异 A–D 全捕获;四卡 gloo `DDP_OK`(cold+两个 warm batch,α 梯度非零,all_gather 一致) |
| Stage2 | `stage2_c09ffdc7bd2f47eaaa2502d9670df725`(四卡、1000 epoch、seed 42);smoke PASS |
| SID | sha256 `38db6a6f…55db`;occupancy `245/256/256`,collision `0.076194`,`l1_hard_er 11.768`;准入 `allow=true`(quant `0.0583`,rank `4.09`,warnings `[]`) |
| Stage3 | `Dec-03-2026_03-23-16`,150/150 epoch,四卡,beam 20;`test_R@10 = 0.0910706`(2,256 命中),`R@5 = 0.0743581` |
| Stage4/归档 | Stage4 `PASS / archive_ready=true / issues=[]`;replay 13/13;R2 `r2:genrec/220/`(52 文件) |

### 与同目标对照(同一 24,772 行)

| 对照 | Δ命中 | Δpp |
|---|---:|---:|
| 纯内容 `base_rq` | **+163** | +0.658 |
| 欧氏同模体 `graphm3` | **−212** | **−0.856** |
| #505 `graphm3_curv` | +19 | +0.077 |
| #507 `graphm3_curv2` | −62 | −0.250 |
| #509 `graphm3_prodcurv` | +155 | +0.626 |
| #511 `graphm3_mobiusprod` | −59 | −0.238 |
| `graphwedge` / `graphm3w` | −195 / −171 | −0.787 / −0.690 |
| `graphm4` / `graphm34` / `graphffl` | −50 / −70 / −48 | −0.202 / −0.283 / −0.194 |
| `graphrecip` | +124 | +0.501 |
| R2 163 / R2 123 | −294 / −310 | −1.187 / −1.252 |

首失 `L1 12,460 / L2 7,829 / L3 1,398 / full 829`;条件 `L2|L1 = 0.3641`、`L3|L2 = 0.6882`;零命中 `L1 0.5030 / L2 0.8190 / L3 0.8755 / full 0.9089`;`er = 11.768`;catalogue L2 `5,601`、L3 `9,166`、gain `1.0766` bits;审计 `0.045442` / swap Δ `+6.42e-5`。

### 曲率轨迹(关键)

- 1–500 epoch cold 恒 0;501 `[+5.6e-4,-9.2e-5,-1.37e-3,-5.5e-4]`;550 `[-1.6e-4,+3.1e-4,-1.6e-4,+1.6e-4]`;750 `[-1.8e-4,-8.0e-4,+1.0e-4,+6.9e-5]`;1000 `[-4.9e-6,-3.1e-6,-1.1e-6,-3.3e-6]`。
- 归一化半径均值 `0.80–0.88`,最大 `5.6–7.4`;有效弯曲角 `s·r_eff` 均值 `0.001`,最大 `0.0124`——几何存在但到端点几乎为零。

### 答案

- **H48/H52**:继续成立。欧氏 VQ 未动,L1 占用 `245` 为全系列最高、`L2|L1 0.3641` 最高,损失保持纯逐点(审计 `0.045442`,graphm3 `0.045208`)。
- **H58/H59**:按设计解除——无 `exp0/log0` 自抵消环;`a(0)=0.0` 精确,冷路径逐比特 `F.linear`,零曲率全栈值与梯度等于 graphm3。
- **H60 REFUTED**:比 graphm3 低 212 命中。
- **H61(中性复现)REFUTED**:布局不同且显著更低。
- **H62 SUPPORTED**:曲率峰值 `1.4e-3` 后在 `weight_decay=0`、`lr=5×LR` 下仍衰减到 `~3e-6`——监督信号本身偏好零曲率。
- **H63 SUPPORTED**:要求的 `c*=±0.3` 符号恢复 20 个种子 0 成功;偶压缩使 `d(c)` 呈 U 形,负曲率目标从 `α=0` 收敛到正 `c`(`sign_probe.log`)。局部 `α=0` 导数符号正确,但有限幅度符号不可辨识。

### 知识增量

四代读出/量化曲率机制全部低于欧氏模体基线(0.099629):−150 / −367 / −153 / −212。即使移除自抵消、精确零退化、双端共享几何、零权重衰减与 5×LR,重构+逐点 Huber 仍把曲率推向零;且给定常数下有限曲率符号不可辨识。可复用的资产是未改动的欧氏栈(L1 占用 245、`L2|L1 0.3641`)。阶段二正向增益条件不满足,跨模体迁移不启动;在没有真正奖励曲率的监督信号前,不再继续读出层几何路线。

### 复核

交付:`results/research/issue513/VERDICT.md`、`DIAGNOSIS.md`、`HYPOTHESES.json`、`stage3_analysis.json`、`stage4_audit.json`、`replay_gen.json`、`sign_probe.log`、`RUN_LOG.md`。
