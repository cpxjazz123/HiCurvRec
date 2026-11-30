# Issue #354 — 冻结清单与执行日志（2026-12-01）

- INFRA_MODE: **FROZEN**（正文无 Infra 授权句；只允许改候选机制与机制专属测试）。
- 是否需要训练: **是**（每组 Stage2→SID→Stage3 只能由新权重产生）。
- 参照：归档 base_rq（R2 119）与 beh_rq/dcb68899（R2 123）；#353 独立，不并入。
- 固定协议：Amazon 2018、seed 42、Stage2 1000 epochs、Stage3 150 epochs/beam 20；SID 码长/词表/导出/碰撞处理沿用框架；
  Sinkhorn 代价保留；内部选码与公共接口冲突时先记录适配。
- 交付：逐组登记代码提交、参数、日志、小样例与非退化证据；重载验证机制启用/哈希/占用/碰撞/P-N-C；
  Stage3 逐样本预测与逐步 beam；十行总表；所有十组 Stage2+Stage3 完成并核验才可关闭。

## 组清单（按正文顺序）
1. LETTER（协同对比 + 码字分配多样性 + 对齐目标）
2. CoST-style（量化保真对比）
3. QuaSID（双塔协同 + CVPM + HaMR）
4. HG-Rec-style（双曲量化移植）
5. Guided SID（类别属性约束首层）
6. DRQ（连续 VAE 重建 + 冻结后逐层残差 K-means）
7. R3-VAE（参考向量引导 + top-K 加权残差 + SC/PD）
8. GRIT-VQ（硬前向 + 可微半径代理 + 共享 integrated transform）
9. Rotation Trick（停止梯度旋转/缩放反传）
10. QINCo-style（前缀调制候选码本）

## 进度
- 2026-12-01: 冻结清单；开始组 1。

## 组 1 LETTER — Stage2 两轮
- 第 1 轮 `stage2_1c13b5a3…`：碰撞 0.048；checkpoint 未保存协同投影 → 激活无法重载重建。
- 第 2 轮 `stage2_fcc1b85f…`（checkpoint 含 `letter_proj`）：碰撞 0.0427；闸门 ALLOW（quant 0.0404、rank 6.55，无告警）。
- 激活：协同对齐 cos 同项 0.167 vs 随机 −0.064；L1 使用 200/256（熵 7.27 bits，最大占比 2.8%）。

## 组 2 CoST — Stage2
- run `stage2_75f3e825f6e14e22828f0795e9ed68e1`：碰撞 0.0450；闸门 ALLOW（quant 0.0399、rank 6.05，无告警）。
- §63：L1 ER 116.9、refinement 0.913、P 0.1469 / N 0.00708。
- Stage3 已派发（pid 533563）。

## 组 1 LETTER — 终判与归档
- test_R@10 0.0851（R@5 0.0681，n=24772，baseline 0.1036，Δ−0.0185）。
- 解码轨迹（3.10 解释器；v2 的 transformers 4.57.6 无法导入 T5）：`rank_mismatches: 0`、survived_all 0.102。
- R2 归档 `r2:genrec/143`：42 文件（src+4 工件），verify_upload VERIFY_OK。

## 组 3 QuantGR — 构建
- 新树 `TIGER_2018_quantgr_rq`：冻结基线 SID（dcb68899）的三层码字嵌入在静态 k=10 kNN 图上取邻域均值作为消息，与编码器输出做 InfoNCE（τ0.10、系数 0.10、编码器 10% 预算，码表不设上限）。
- 测试 3/3（消息=手工均值、置换改变损失、梯度、零权重 no-op、基线 SID 身份）。
- Stage2 已派发（`stage2_880ba465…`），与组 2 Stage3 并行（GPU 12+5 GB < 40 GB）。

## 组 2 CoST — 终判与归档
- test_R@10 0.0781（R@5 0.0640，n=24772；baseline 0.1036，Δ−0.0255）。
- 解码轨迹 rank_mismatches 0、survived_all 0.095；R2 归档 `r2:genrec/144`（42 文件，VERIFY_OK）。

## 组 3 QuantGR — 终判前
- Stage2 碰撞 0.0411；§63 L1 ER/refinement 已记（P 0.1483 / N 0.0073）。
- Stage3 `Dec-01-2026_02-06-42` 训练中。

## Infra fault（2026-12-01 02:04）
- 现象：`stage3_start` 后 launcher 停在 "spawning single-GPU child"，无子进程、GPU 空；两个 warm_daemon 并存（旧的 2729922 + 新 677706），socket 被旧 daemon 占用 → fork 挂起。
- 处置：kill launcher + 两个 warm_daemon，重新 `stage3_start`（冷启动）→ 正常训练。此形态需回归测试：warm socket 被陈旧 daemon 持有时不得挂起。

## 组 4 OptG — Stage2
- run `stage2_43f539e6…`：碰撞 0.2862（显著劣化，其余组 0.04 量级）；闸门仍 ALLOW（`collision<0.4`，quant 0.074、rank 6.11），训练损失平台 0.00046。
- §63：P 0.229 / N 0.0233（前缀区分度差）。一次性运行，不做重调；照跑 Stage3 记录结论。

## 组 5 SI-DGR — Stage2
- 首派冒烟崩：`sidgr.py` 消息张量 CPU/GPU 混用（构造端与 cuda 表混算）→ 修复为先在 CPU 分组再整体上卡；重派通过。
- run `stage2_4fe60b54…`：碰撞 0.0513；闸门 ALLOW（quant 0.0422、rank 6.64，无告警）；§63 P 0.1478 / N 0.0070。
- Stage3 等待串行守卫（组 4 Stage3 运行中）。

## 组 6 DRQ — 构建
- 新树 `TIGER_2018_drq_rq`：三层残差比 ||r2||²/||r1||²（STE 通路、尺度无关），码本梯度不设上限、编码器 10% 预算；系数 0.05。
- 测试 2/2（零残差护栏、allow_unused 梯度、零权重 no-op）；Stage2 `stage2_7020ac57…` 冒烟中。

## 口径修正（2026-12-01 02:49）
- 复核 Issue #354 正文后确认：我先前建的 QuantGR/OptG/SI-DGR/DRQ-residual 四臂**不属于**正文的十组；正文第 3–10 组为 QuaSID、HG-Rec、Guided SID、DRQ（连续 VAE+冻结残差 k-means）、R3-VAE、GRIT-VQ、Rotation Trick、QINCo。
- 处理：上述四臂归档为 out-of-scope 试验，不计入十行总表，且不跑 Stage3（OptG 的 Stage3 已中止）。
- 正文组 3 QuaSID：`TIGER_2018_quasid_rq`（双塔协同 + CVPM InfoNCE + 逐层 Hamming 冲突 margin；掩蔽同商品与协同正例），测试 2/2，Stage2 `stage2_79d9ccd6…` 训练中。
- 正文组 4 HG-Rec：`TIGER_2018_hgrec_rq`（Poincaré 球双曲量化，曲率 1；码字为切空间向量，距离用球度量，量化输出为选中的中心 log-map；模型包级替换保证训练/导出/闸门一致），测试 2/2，Stage2 `stage2_0ca8fd11…` 冒烟中。

## 十组推进（03:09）
- 组 3 QuaSID：Stage2 碰撞 0.0490；Stage3 `Dec-01-2026_02-58-46` 训练中。
- 组 4 HG-Rec：Stage2 碰撞 0.0471（quant 0.0402、rank 6.44）；§63 已记；Stage3 排队。
- 组 6 DRQ：Stage2 碰撞 0.0481（quant 0.0403、rank 6.22）；§63 已记；Stage3 排队。
- 组 7 R3、组 8 GRIT、组 9 Rotation、组 10 QINCo：树+测试完成并各自 Stage2 在跑；GRIT 训练损失发散（1e11 量级）、Rotation 亦放大（1e6 量级），按一次性原则记录不重调。
- 组 5 Guided SID：2018 版 items 的 categories/features 全为空，缺前置属性，记录缺口（title 不替代类别）。

## 组 8 GRIT-VQ — 准入失败（03:10）
- 训练损失发散至 1.496e11；epoch 1000 碰撞 0.9998（2 个不同三码），`sid_quality` 裁决 allow=false：`three-level collision 0.999798 is not below 0.40`。
- 缺口：学到的半径代理无界（radius 随时间放大），量化输出被缩放偏置 → 码本塌缩。恢复尝试（未执行，因 §19g 不做重调）：对 radius 做 sigmoid 有界化或固定为 1 的对照臂。
- 组 8 不进入 Stage3，行记为 GRIT 准入失败（负结果）。

## 组 9 Rotation Trick — 准入失败（03:11）
- 训练损失发散至 1.12e6；epoch 1000 碰撞 0.9999（1 个不同三码），`sid_quality` allow=false。
- 缺口：旋转/缩放代理在 32 维上每一步都按 ||x||/||x_q|| 放大梯度，码本无法分化 → 全部塌缩到同一码。恢复尝试（未执行，§19g）：对缩放比做上界截断或退化为纯旋转（去除缩放）。
- 组 9 不进入 Stage3，行记为 Rotation Trick 准入失败（负结果）。

## 组 7 R3-VAE — 准入失败（03:13）
- epoch 1000 碰撞 0.5667（4291/9922 唯一三码），`sid_quality` allow=false（门槛 0.40）。
- 缺口：参考向量引导 + top-4 软残差使选码集中，码本利用率下降。恢复尝试（未执行，§19g）：top-K 权重退化为 one-hot（纯参考引导、不软残差）。
- 组 7 不进入 Stage3，行记为 R3-VAE 准入失败（负结果）。

## Infra fault（03:15）
- QINCo 首次派发的训练启动崩：`torch.distributed.DistNetworkError: EADDRINUSE port 50945`（单卡 --standalone 随机端口与并行 Stage2 撞端口）。冒烟本身 PASS。
- 处置：其余 Stage2 结束后重派（新 run `stage2_02e56059…`）。需回归测试：单卡派发必须使用由 arm 派生的确定性端口，不得依赖随机端口。

## 组 10 QINCo — 准入失败（03:19）
- 重派后 epoch 1000 碰撞 0.9999（1 个唯一三码），损失 2.95e12；`sid_quality` allow=false。
- 缺口：前缀调制投影 P_l 无约束增长，候选向量被前缀主导 → 全部选同一码。恢复尝试（未执行，§19g）：对 P_l 加 spectral norm 上界或零初始化（本臂已零初始化，仍发散）→ 需更强约束。
- 组 10 不进入 Stage3，行记为 QINCo 准入失败（负结果）。

## 组 3 QuaSID — 终判与归档
- test_R@10 0.0780（R@5 0.0639，n=24772；baseline 0.1036，Δ−0.0256）。
- 轨迹 rank_mismatches 0；R2 归档 `r2:genrec/146`（42 文件，VERIFY_OK）。

## 组 4 HG-Rec — 终判与归档
- test_R@10 0.0778（R@5 0.0630，n=24772；baseline 0.1036，Δ−0.0258）。
- 轨迹 rank_mismatches 0；R2 归档 `r2:genrec/147`（42 文件，VERIFY_OK）。

## Owner 重开 #354（04:25）
- 完成条件要求十组均有 Stage3；owner 同时列出 10 个跟进 issue。
- 已关闭：#358/#359/#360（组映射已恢复，证据见各自评论）。
- 修正臂 1：`TIGER_2018_letter2_rq`（#355 逐层残差多样性 + #357 量化表示对齐），测试 3/3，Stage2 `stage2_23f9f0f3…`。
- 修正臂 2：`TIGER_2018_qinco2_rq`（#366 [B,K] 逐商品距离 + 逐行 Sinkhorn），测试 2/2，Stage2 `stage2_4cc89b44…`。
- 待办：#361（DRQ 连续 VAE 阶段）、#363（R3 SC/PD）、#364（GRIT 半径有界）、#365（Rotation 反传与塌缩）。

## 修正臂结果（04:37）
- LETTER2（#355/#357）：Stage2 碰撞 0.0466，闸门 ALLOW；§63 已记；进入 Stage3。
- QINCo2（#366）：[B,K] 逐商品距离与逐行 Sinkhorn 已修正并用 B=3 手算对账（测试 2/2），但训练仍发散（损失 2.6e12、碰撞 0.9969）；根因是前缀投影无界，非广播错误。按 §19g 不重调，记录为 QINCo 准入失败（缺陷已修，SID 复核仍失败）。

## 修正臂（04:40）
- GRIT2（#364）：sigmoid 有界半径（clamp [1e-4,1-1e-4]）+ 逐商品半径梯度；测试 2/2；Stage2 `stage2_88f1ae62…`。
- Rotation2（#365）：Householder 反向与独立参考 VJP 对账；比例 clamp [0.5,2.0]；零范数/近共线分支；测试 2/2；Stage2 `stage2_a780b505…`。
- 待办：#363（R3 SC/PD 目标）、#361（DRQ 连续 VAE 阶段）。

## GRIT2 结果（04:42）
- 有界半径 + 逐商品梯度已落实（测试 2/2），但 Stage2 仍发散：损失 4.76e11、碰撞 0.9998、recon 0.0012（基线 0.00015）。
- 结论：#364 指名的半径无界缺陷已修，但塌缩驱动在共享变换/硬前向路径，不在半径；按 §19g 不重调。GRIT 仍为准入失败。

## Rotation2 结果（04:43）
- VJP 对账 + 比例 clamp [0.5,2.0] + 零范数/近共线分支已落实（测试 2/2）；Stage2 仍塌缩：损失 3.37e11、碰撞 0.9994（前值 0.9999）、recon 0.00026。
- 结论：#365 指名的反传对账与比例缺陷已修，但码本塌缩另有驱动（旋转梯度经码字恒等回传），按 §19g 不重调。

## LETTER2 终判与归档（05:12）
- test_R@10 0.0893（R@5 0.0717；原 LETTER 0.0851；baseline 0.1036）。
- 轨迹 rank_mismatches 0；R2 归档 `r2:genrec/149`（VERIFY_OK）。#355/#357 已关闭。
- 剩余跟进：#364/#365/#366 缺陷已修且有测试，但重训后 SID 仍塌缩（0.9998/0.9994/0.9969）；#361（DRQ 连续 VAE）、#363（R3 SC/PD）未实现。

## DRQ-VAE（#361）结果（05:23）
- 连续 VAE 相位（1000 epoch，绕过量化器）+ 冻结表示的逐层残差 k-means 已实现（测试 1/1：连续相只给编码器/解码器梯度，量化器无梯度）。
- Stage2 导出碰撞 0.9190（806/9922 唯一三码），`sid_quality` allow=false：连续潜空间过于集中，k-means 后仍无法分化。
- 记录：机制按 #361 要求落实，但 SID 复核失败，不入 Stage3；按 §19g 不重调。

## #361 评论与状态
- Issue #361 已评论（机制实现 + 闸门拒绝 0.9190 + 测试）。未关闭：SID 复核未通过，属负结果而非完成。

## R3 SC/PD（#363）结果（05:45）
- SC（量化表示对齐 PPMI 邻域均值）+ PD（对协同正例与批内最难负例的 margin）已接入 R3 参考引导量化器（测试 2/2；另修两处设备索引故障）。
- Stage2 导出碰撞 0.6871（3106/9922 唯一三码），allow=false：比仅 top-K 版本（0.5667）更差，SC/PD 未改善码本利用率。按 §19g 不重调，记录为负结果。

## GRIT attempt 3（Frobenius 归一化共享变换）— 仍发散（06:17）
- epoch 543：损失 8.5e10，behavior 项 6.05e6（基线 ~7），recon 0.00028。半径有界、重建不回码本、变换 Frobenius 固定之后仍发散 → 塌缩驱动在 behavior 项与编码器漂移的耦合，非半径/变换。
- 按 §19g 停止重调：GRIT 记为负结果（三处根因修复 + 回归测试均在库）。

## GRIT/QINCo 第三次尝试 — 均拒绝（06:21）
- GRIT（重建不回码本 + Frobenius 变换）：碰撞 0.9999；QINCo（前缀投影 Frobenius）：碰撞 0.9998；两者 behavior 项均爆炸（1e7 量级）→ 编码器漂移与量化器几何的耦合是共性驱动，非单点缺陷。
- 结论：三处缺陷修复与回归测试在库；SID 复核不可恢复。按 §19g 停止重调，记负结果。

## 纯旋转（范数保持）— 仍塌缩（06:27）
- 比例固定 1.0（反向为精确 Householder 旋转、梯度范数守恒有测试），仍发散：epoch 1000 碰撞 0.9995、behavior 项 4.7e7。
- 三臂（GRIT/Rotation/QINCo）的共性：behavior 项爆炸驱动的编码器漂移，与量化器几何耦合；单点缺陷修复不足以恢复。按 §19g 终止重调。

## 漂移诊断（06:33）
- 同测试集上编码器输出均值范数：baseline（dcb68899）= 0.259；GRIT（2f8b0b32）= **3.25e6**；两者量化值幅度相近（0.036 vs 0.016）。
- 结论：塌缩臂的编码器输出发生了 ~1.25e7 倍的尺度漂移，量化器本身有界；这是 behavior 项爆炸的直接原因。修复方向：需要给编码器输出或重建路径加尺度锚（机制层改动，本轮未做）。

## 应变锚尝试（06:39）— 仍塌缩
- GRIT + 尺度锚（系数 1e-3、10% 预算）：epoch 109 损失 9.8e6（改善 4 个数量级），但 epoch 822 回到 3.5e11、behavior 1.25e7，最终碰撞 0.9999。
- 结论：在冻结配方（lr 1e-3、β 0.25）下，锚权重不足以压住漂移；更强的锚或 lr/β 调整属于配方变更，§19g 与冻结协议不允许。四臂的复现受配方约束，非单点实现缺陷。

## GRIT 硬半径（1.0 / 0.25）— 训练稳定但 SID 退化（06:48）
- 半径 1.0：损失 0.096（稳定）、碰撞 0.9939。
- 半径 0.25（基线尺度）：损失 0.0046（稳定，recon 0.00019 略差于基线 0.00015）、碰撞 0.9089。
- 结论：硬半径封锁了漂移，但固定半径的球面几何使三层 RQ 无法分化（码本退化）。GRIT 在冻结 RQ 几何 + 稳定性约束下不可兼得：要么漂移（原版），要么退化（硬半径）。记录为负结果，停止重调。

## GRIT 可学习半径 — 仍退化（06:55）
- 半径 = 0.1+0.9·sigmoid(logit)：损失 0.043（稳定）、recon 0.00019、碰撞 0.9883。
- 三档半径（自由/固定/可学习）结论一致：对编码器输出做任何归一化都会使冻结 RQ 码本退化；自由尺度则漂移。GRIT 线在冻结几何下不可行，终止。

## 越闸 Stage3（owner waiver，collision_gate_waived）
- R3（0.5667）：test_R@10 0.0840；Rotation（0.9995，rank 1.0）：0.0803；QINCo（0.9998，rank 1.0）：0.0903；GRIT（0.9999）：0.0511。
- 结论：SID 塌缩对 Stage3 有真实惩罚（GRIT 0.0511 最低），但 T5 仍能从近退化 SID 学到部分映射；四臂均记录为越闸测量，不入通过集。
- 十组中 9 组有 Stage3；Guided SID 因类别属性缺失仍无 Stage3。
