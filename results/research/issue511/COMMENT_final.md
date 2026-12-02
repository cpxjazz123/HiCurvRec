## 结论:#511 全链完成 —— 有符号乘积 Möbius 残差量化数值安全、码本不塌,但曲率退化为 0,比 graphm3 低 153 命中

单次正式运行,无重跑、无多种子、无消融(§19g)。第一次派发在 epoch 501 因“同一曲率张量被逐 batch 重复反传”崩溃(无 SID),修复并补回归测试后重跑,该次为唯一正式运行。

### 链路状态

| 段 | 结果 |
|---|---|
| 实现 | `stage2_RQ-VAE/TIGER_2018_graphm3_mobiusprod_rq`(复制 `graphcoord/TIGER_2018_graphm3_rq`);新增 `mobiusq.py`、`model/mobius.py`、`mobius_reference.py` 与两组测试;4×8 有符号曲率、有界压缩、切空间欧氏 VQ/KMeans、Möbius 递推 |
| 单测/变异/烟雾 | 52 passed;零曲率与 graphm3 数值等价(<1e-6);左消去恒等式;quant_loss 对 α 梯度精确隔离;α=0 处四参数非零梯度;变异 A–D 全部捕获;四卡 gloo `DDP_OK world=4 loss=1.0625 graph=0.0105 c=[7.5e-4,…,−7.5e-4]` |
| Stage2 | `stage2_d3e14557bb6848da8385cc9bd501be12`(四卡、1000 epoch、seed 42);smoke PASS |
| SID | sha256 `8987679e…a1e9`;occupancy `230/256/256`,collision `0.079419`,`l1_hard_er 16.550`;准入 `allow=true`(quant `0.0598`,rank `4.13`,warnings `[]`) |
| Stage3 | `Dec-03-2026_02-39-16`,150/150 epoch,四卡,beam 20;`test_R@10 = 0.0934523`(2,315 命中),`R@5 = 0.0757710` |
| Stage4/归档 | Stage4 `PASS / archive_ready=true / issues=[]`;replay 13/13;R2 `r2:genrec/218/`(53 文件) |

### 与同目标对照(同一 24,772 行)

| 对照 | Δ命中 | Δpp |
|---|---:|---:|
| 纯内容 `base_rq` | **+222** | +0.896 |
| 欧氏同模体 `graphm3` | **−153** | **−0.617** |
| #507 `graphm3_curv2` | −3 | −0.012 |
| #505 `graphm3_curv` | +78 | +0.315 |
| #509 `graphm3_prodcurv` | +214 | +0.864 |
| `graphwedge` / `graphm3w` | −136 / −112 | −0.549 / −0.452 |
| `graphm4` / `graphm34` / `graphffl` | +9 / −11 / +11 | +0.036 / −0.044 / +0.044 |
| `graphrecip` | +183 | +0.739 |
| R2 163 / R2 123 | −235 / −251 | −0.949 / −1.013 |

首失 `L1 12,504 / L2 7,790 / L3 1,315 / full 848`;条件 `L2|L1 = 0.3650`、`L3|L2 = 0.7063`;零命中 `L1 0.5048 / L2 0.8192 / L3 0.8723 / full 0.9065`;`er = 16.550`;catalogue L2 `5,541`、L3 `9,134`、gain `1.0825` bits;审计 `0.044990` / swap Δ `+6.42e-5`。

### 曲率轨迹(关键)

- 1–500 epoch 恒为 `(0,0,0,0)`(cold ramp);501:`[-1.20e-4,-1.51e-4,-2.09e-4,-1.38e-4]`;550 约 `-6e-5`;750 约 `-3e-5`;1000 约 `-4e-6…-4.8e-6`。
- 切空间半径均值 `0.163–0.185`、最大 `1.25–1.60`,流形半径与切空间半径在 `1e-6` 内相等(因 `|c|<5e-6`)——所有域有界,无边界触发。

### 答案

- **H48/H52**:再次确认。欧氏选码 + 纯逐点监督使码本健康(230/256/256,ER 16.55),无成对损失竞争;审计 `0.044990` 与 graphm3 的 `0.045208` 同档。
- **H53 SUPPORTED(带限定)**:递推几何没有破坏码本,但略逊于 graphm3(占用 230 vs 239,碰撞 0.0794 vs 0.0713),没有变好。
- **H54 SUPPORTED**:单测证明零曲率前向与梯度等价于 graphm3;但真实运行中 `a(0)=7.3e-12` 的 float32 残差经 KMeans 放大,使 SID 布局完全不同。
- **H55 REFUTED**:比 graphm3 低 153 命中。
- **H56 REFUTED**:不是“中性复现”——布局不同且低 153,但这是布局敏感性(几何数值为零),不是曲率效应。
- **新增 H57 SUPPORTED**:在冻结的 cold-ramp + 重构/逐点 Huber 驱动下,四个曲率参数实质不可辨识:峰值仅 `2e-4` 后衰减到 `5e-6`;合成实验表明切空间输出损失无法区分 `c` 与 `−c`,只有中间 Möbius 残差目标才能定号。声明中的“自适应曲率”从未真正激活。

因此按 issue 的阶段二条件(需相对 graphm3 明确正向增益),跨模体迁移不启动。后续若继续,必须先让曲率可辨识(对中间 Möbius 残差设损失或加防衰减先验),而不是再调 ramp 或超参。

### 复核

交付:`results/research/issue511/VERDICT.md`、`DIAGNOSIS.md`、`HYPOTHESES.json`、`stage3_analysis.json`、`stage4_audit.json`、`replay_gen.json`、`RUN_LOG.md`。
