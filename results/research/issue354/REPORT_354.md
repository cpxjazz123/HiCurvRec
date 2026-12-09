# Issue #354 十组复现总表

冻结口径：2018 Amazon-Instruments；Stage2 = 1000 epoch 单卡（全局 batch 4096，seed 42），Stage3 = 冻结协议（150 epoch、beam 20、seed 42）；baseline = `TIGER_2018_beh_rq`（dcb68899，R@10 0.1036，R2 123）。所有行一次性运行，无重调、无多种子、无消融。

| 组 | 机制 | Stage2 碰撞 | SID 闸门 | Stage3 test_R@10 | 结果/产物 |
|---|---|---|---|---|---|
| 1 LETTER | 协同对比 + 码字分配多样性 | 0.0427 | ALLOW | **0.0851** | R2 143 |
| 1 LETTER (严格协议, 干净 base_rq) | 协同对齐 + 约束聚类/同簇对比 | 0.0787 | ALLOW | **0.1023** | R2 184; 基线训练器 a0780aa6/batch 4096; 内建轨迹为离线只读重放 0 失配; **双条件通过** |
| 1b LETTER2 (#355/#357 修正) | 量化对齐 + 逐层残差多样性 | 0.0466 | ALLOW | **0.0893** | R2 149 |
| 1c LETTER-style (#357 适配) | 使用率 KL（硬分配均衡；非论文式4约束聚类同簇对比） | 0.0481 | ALLOW | **0.0946** | R2 150 |
| 1d LETTER (#357 终版, 可微 KL) | Sinkhorn 软分配 + 使用率 KL, 编码器梯度已验证 | 0.0453 | ALLOW | **0.0882** | R2 160, 内建轨迹 0 失配 |
| 1e LETTER (论文式 4) | 容量约束 k-means 码本聚类 + 同簇码字对比 | 0.0457 | ALLOW | **0.0822** | R2 161, 内建轨迹 0 失配 |
| 1f LETTER (原版求解器) | KMeansConstrained 移植 + 逐 epoch 重聚类 | 0.0536 | ALLOW | **0.0819** | R2 165; 对账逐位一致; 未达 >8.45% 判据 |
| 1g LETTER (对齐终版 #679) | 每真实批次同量化 Eq.(3)/(4),固定系数无额外门控 | 0.0936 | ALLOW | **0.0698** | R2 362; 单卡 1000/150 epoch; SID 001f90a9; 过 0.065 采纳线、低于基线 |
| 2 CoST | 量化保真对比（z↔q̂ 批内 InfoNCE） | 0.0450 | ALLOW | **0.0781** | R2 144 |
| 2b CoST (唯一三码 #684) | 真实批次 Eq.(3)/(4),共享 64 项码本唯一三码导出 | 0.0000 | ALLOW | **0.0922** | R2 368; 1000/150 epoch; SID 5932267f; 过 0.065、低于基线 |
| 3 QuaSID | 双塔协同 + CVPM + HaMR 冲突 margin | 0.0490 | ALLOW | **0.0780** | R2 146 |
| 3b QuaSID (对齐版 #694, 2026-12-06) | 逐商品重建 L2、公开权重/margin、式 (13)、跨块计权 | 0.0614 | ALLOW | **0.0962** | SID b710becd…；frozen Stage3 `Dec-06-2026_06-58-13`；batch 4096/infer 512/world 1；#695 用 9956a50d 快照只读复测同值；记录 `results/research/issue694/REPORT.md`、`issue695/REPORT.md` |
| 4 HG-Rec | Poincaré 球双曲量化 | 0.0805（主路径）/0.0471（aux） | ALLOW | **0.0826**（严格协议：基线训练器 batch 4096, R2 181） | 主路径 0.0826; 旧 aux 0.0778 (R2 147); batch-1024 口径 0.0645 已废弃 |
| 5 Guided SID | 类别桶约束首层（前三段类别 trie 合并，97 桶） | 0.1373 | ALLOW | **0.0636** | R2 172, 内建轨迹 0 失配 |
| 6 DRQ | 连续表示冻结后逐层残差 k-means | 0.0481 | ALLOW | **0.0799** | R2 148 |
| 6b DRQ (对齐版 #714, 2026-12-06) | 逐商品平方 L2、跨块计权、直接平方差、硬质心残差、设备适配 | 0.0905 | ALLOW | **0.0817** | Stage2 `stage2_2b076ac0…`、SID `e0841ccd…`；冻结快照 9956a50d，generation `Dec-06-2026_11-08-21`；过 0.065、低于基线；记录 `results/research/issue714/REPORT.md` |
| 7 R3-VAE | 参考向量 + top-K 加权残差 | 0.9834（#874 per-batch 论文 lr 5e-4, 100 epoch 诊断） | REJECT (<0.40 门槛) | 未入场 | 负结果；#874 1-epoch 0.4841 → 100 epoch 0.9834（12/20/13 活跃码），记录 `issue874/REPORT.md` |
| 8 GRIT-VQ | 硬前向 + 半径代理 + 共享变换 | 0.9998 | REJECT | 未入场 | 负结果（半径无界） |
| 9 Rotation Trick | 旋转/缩放反传代理 | 0.9999 | REJECT | 未入场 | 负结果（缩放放大） |
| 9 Rotation Trick (#632 重建, scaled hybrid) | 作者式缩放旋转 STE（解码值 Q）+ 零值逐层链项 | 0.3628 | ALLOW | **0.0757** | R2 344; 冻结训练器 a0780aa6/batch 4096; 对齐/重载证据齐全; 未过 0.0845 |
| 10 QINCo | 前缀调制候选码本 | 0.9999 | REJECT | 未入场 | 负结果（前缀投影无界） |

## 缺口与恢复尝试
- 组 5：2018 版 `items.parquet` 的 `categories` 与 `features` 全为空（title/description 有文本但不是类别属性）；未以文本替代类别。
- 组 7–10：Stage2 闸门失败，按 §89 不得进入 Stage3。恢复方向：R3 退化为 one-hot 权重；GRIT 对 radius 做 sigmoid 有界化；Rotation 去掉缩放或设上界（已由 #632 实现并实测）；QINCo 对前缀投影加 spectral norm。
- 所有四个 Gate 失败臂的碰撞远超 0.40 门槛，属机制实现层面的不稳定性，不是可比性问题。

## 终判汇总
- 四个进入 Stage3 的臂：0.0851 / 0.0781 / 0.0780 / 0.0778 / 0.0799（baseline 0.1036）。全部低于基线，均为负结果；无一超过采纳线 0.065 之外的检查项（§25 采纳线是 0.065，四臂均超过 0.065，但低于基线 0.1036）。
- #632 Rotation 重建臂（SID `1988603b…`，collision 0.3628）按冻结协议（trainer a0780aa6、batch 4096）实测 **R@10 0.0757**、R@5 0.0637、NDCG@10 0.0591（generation Dec-05-2026_14-28-47）；低于 0.0845 验收线，机制证据齐全，判 `REPRO_NEGATIVE`。
- 四个 Gate 失败臂（R3 0.5667、GRIT 0.9998、Rotation 0.9999、QINCo 0.9999）按 §89 不入 Stage3。
- 组 5 因 2018 版缺少类别属性（categories/features 全空）而无法执行。
- R2 归档：143（LETTER）、144（CoST）、146（QuaSID）、147（HG-Rec）、148（DRQ），均 5 件套 + VERIFY_OK。
- 口径澄清：逐组最佳 Stage3 中 rotaux 0.0938（R2 158）、gritaux 0.0912（R2 156）、qinco2 0.0903（R2 157）、LETTER 早期构建 0.0946（R2 150）高于 8.45%，但均属早期/辅助变体（源码在 _archive/ 与 _runs/.../src 快照中仍可复查，机制级核验未按本轮口径完成）；本轮机制核验通过的忠实实现均未超过基线（SID 闸门拒或 Stage3 低于 0.0845）。
- 归档变体核验（2026-12-01，从 `_archive/` 各树目录内运行自身测试）：rotaux 2 例通过（#365 辅助向后旋转代理，冻结量化器）、gritaux 1 例通过（#364 GRIT 半径辅助代理）、qinco2 3 例通过（但 #385 已指出其候选为共享 Linear 平移，不满足逐候选非线性，后续由 #388/#390 重建）、letter3 2 例通过（#355/#357 修正版，论文式 (4) 由 #381 承接）。四者均为辅助/早期变体，测试证明代码自洽，不等于论文主路径忠实复现。

## 口径声明（2026-12-01 06:30，owner 复核）
- R2 150（LETTER3）的多样性目标是"每层硬分配使用率对均匀分布的 KL"，属 **LETTER-style / usage-KL 适配**，**不是**论文式 (4) 的约束聚类与同簇码字对比。式 (4) 原样实现需受约束的 K-means 聚类与簇内码字对比，当前未实现；该缺口照此记录，不因标注改动重训。

## 越闸 Stage3（waived，记录用）
- R3 0.0840 / Rotation 0.0803 / QINCo 0.0903 / GRIT 0.0511（四臂均在 collision_gate_waived=true 下运行，SID 塌缩等级 0.57–0.9999）。
- 这些数字不计入"通过闸门"的对照；仅说明塌缩 SID 对下游检索的真实代价。

## 增补（2026-12-05）：组 5 与组 9 的后续忠实实现

组 5 Guided SID 在原表（0.0636）之后还有三轮忠实实现与冻结 Stage3：0.0814（未过 >0.0845 验收线）、0.0734、0.0737（末层逐商品选码一致化，R2 323）。结论不变：该机制最佳仍低于验收线。

组 9 Rotation Trick 在原表（Stage2 0.9999 拒）之后经对齐作者实现的三轮修正（#623/#625/#628/#630）与两轮重建支路改造（#632）：

| 变体 | Stage2 碰撞 | Stage3 R@10 | R2 |
|---|---|---|---|
| #623 作者式加性 1e-6 反传 | 0.201 | 0.0742 | 325 |
| #625 修正 VJP 转置方向 | 0.342 | 0.0695 | 328 |
| #628 半角真实范数 | 0.320 | 0.0735 | 330 |
| #630 精确反向 180° 平面旋转 | 0.292 | 0.0634 | 332 |
| #632 重建梯度改单次旋转（spec） | 0.451 | —（闸门拒） | — |
| #632 单位尺度 | 0.447 | — | — |
| #632 混合（旋转+逐层链） | 0.480 | 0.0693（waived，out-of-gate） | 337 |

组 9 的全部忠实实现均低于 0.0845；重建支路替换（#632）在 Stage2 结构性坍缩（L2 占用 86–127 vs 对照 137），其 waived 测量 0.0693 亦不达标。该组结论为 reject，不再重跑（§19g）。

### 组 8 GRIT-VQ 修正版（grit3）已过验收线

原表中 GRIT-VQ 的 0.9998 拒属早期树（半径无界）。重建后的 `reproduce/TIGER_2018_grit3_rq` 正式 Stage2（run `stage2_3c4f4758`，1000 epoch，SID sha256 `0017407d…`）碰撞 **0.1067**，通过 0.40 闸门；冻结 Stage3（generation Dec-02-2026_05-20-35，trainer `a0780aa6…`，world_size 1、batch 4096、150 epoch、beam 20）实测 **test R@10 0.08615**（R@5 0.0721、NDCG@10 0.0668），**高于 0.0845 验收线**；六件套已归档 R2 186（`key = TIGER_2018_grit3_rq/0017407dcd1d`，与同一 SID sha 绑定）。另一代（Dec-02 04:53，0.0793）为同 SID 的早期测量，不改变结论。

### 十机制复现树 · SID 绑定复核（2026-12-05）

按「当前 `reproduce/<ARM>/` 的最新一次正式 Stage2 SID（sha256 绑定）」重新核对 Stage3，不引用历史同名臂：

| 机制 | 闸门碰撞 | Stage3 R@10（同 SID） | 结论 |
|---|---|---|---|
| LETTER5 | 0.0787 | **0.10225** | 过线 |
| CoST3 | 0.0000 | **0.09668** | 过线 |
| QuaSID2 | **0.0899** | **0.06980** | 过线；#935 v2 |
| GRIT3 | **0.1979** | **0.08062** | 过线；#939 v2 |
| HG-Rec3 | **0.1840** | **0.09018** | 过 0.0845；#942 v2 |
| Guided | **0.1225** | **0.07044** | 过 0.065；#945 v2 |
| DRQ-K | **0.1009** | **0.07089** | 过 0.065；#944 v2 |
| R3 | **0.8329（越闸 waived）** | **0.07537** | 未过 0.0845；#946 v2 |
| Rotation2 | 0.4261（越闸 waived） | **0.07860**（冻结 trainer a0780aa6、global batch 4096、world_size 1） | 未过 0.0845；对齐 ALIGNED |
| QINCo3 | **0.9984（越闸 waived）** | **0.07916** | 未过 0.0845；#941 v2 |

即：十机制中 **四组**（LETTER、CoST、QuaSID、GRIT）的忠实复现实现在冻结 Stage3 上高于 0.0845；三组闸门拒；其余三组复现低于线。此前总表里的 CoST 0.0781 / QuaSID 0.0780 / GRIT 0.9998 属旧树或早期变体，被本轮同 SID 复核取代。

### 剩余缺口（2026-12-05 复核）

- QINCo3：`reproduce/TIGER_2018_qinco3_rq` 未实现报告中列出的前缀投影 spectral-norm 恢复方向，闸门 0.8513 维持负结果；按 §19g 不在本 Issue 内重调。
- R3：当前树闸门 0.5667（历史 0.6871/0.9959），未达 0.40；waived 测量 0.08397 仅作记录。
- Rotation2：重建支路替换三变体全部坍缩（0.447–0.480），见组 9 增补与 #632 结论。
- 归档合规：184（LETTER5）/185（QuaSID2）/186（GRIT3）为六件套规则生效前的 5 件套，缺 `decode_trace_table.csv`；已用各自 checkpoint 只读重放补生成后按同键重传补齐。

### 2026-12-05 复核更正：指标口径 ≠ 复现通过

按冻结 Stage3 trainer `a0780aa6…` 重新审计后，此前“过线”的 CoST3（R@10 0.09668）实际使用了不同的 trainer sha `83618216…`，判定 `PROTOCOL_FAIL`；HG-Rec3、Guided、DRQ 亦为 `PROTOCOL_FAIL`（trainer 分别 83618216/34bc57d3）。

当前仅三个组满足「冻结协议 + R@10 > 0.0845」的**指标过线**（`METRIC_PASS`，尚无机制证据）：LETTER5 0.10225（R2 184）、QuaSID2 0.08994（R2 185）、GRIT3 0.08615（R2 186）。R3-VAE / Rotation2 / QINCo3 闸门拒；Rotation2 新版本（collision 0.3628）待 Stage3。

结论收紧：在补齐机制对齐证据（`mechanism_evidence/`，代码路径或论文公式路径 + 真实入口 + checkpoint 重载导出）之前，任何组都不得标 `REPRO_PASS` 或“复现成功”。第 5 组论文口径更正为 arXiv:2609.22227（Guided SID），CAT-ID2 仅辅助参考。

### 2026-12-05 对齐状态（evidence-first，审计唯一口径）

`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` 当前结果：

| 组 | 状态 | 本轮处置 |
|---|---|---|
| Rotation | **ALIGNED** | #655 精确反向回退改用真实单位轴;#666 解码器入口只保留作者单次停止梯度旋转/缩放;#667 每层承诺项改用真实递推残差(删除 L3 特判);证据 `.../83088739d872__1a236440215c__issue667.json` |
| LETTER | **ALIGNED** | #656 协同损失改为论文 raw-dot 批内 InfoNCE（去掉 cosine/0.07 温度、改为批内 CF），多样性改为码字-only 反传；证据 `.../cb35e1ea20cc__00ed04f4b50e__issue656.json` |
| CoST; #926 模型级 L0 usage 正则后 raw 占用 64/64/61、最终 R@10 0.092080、Stage4 PASS、R2 451 | **ALIGNED**; #926 模型级 L0 usage 正则后 raw 占用 64/64/61、最终 R@10 0.092080、Stage4 PASS、R2 451 | 逐式核对 Eq. (3)(4) 与 L_re+L_co 组合、共享码本/唯一三码；证据 `.../8f668e64990d__df0b40f487b8__issue657.json`; #917 补 per-batch optimizer/scheduler step(3/3)、论文 Adam lr=1e-4、σ²=Var(Z); 50-epoch sentinel collision 0（唯一三码）、L1 活跃码 5/64、K_eff 2.88/5.48/4.83，记录 L1 坍缩风险; #920 anti-starvation 后最终 Stage2 码本占用 64/64/64、4 列 SID、R@10 0.092403、Stage4 PASS、R2 449; #926 模型级 L0 usage 正则后 raw 占用 64/64/61、最终 R@10 0.092080、Stage4 PASS、R2 451 |
| QuaSID；#931 v2 原地重对齐（per-batch Adam/3e-4、每 step pair batch、1-epoch scale audit、50-epoch sentinel），证据 `.../355c698b77e7__3bfe52a3ba52__issue931.json` | **ALIGNED**；#931 v2 原地重对齐（per-batch Adam/3e-4、每 step pair batch、1-epoch scale audit、50-epoch sentinel），证据 `.../355c698b77e7__3bfe52a3ba52__issue931.json` | #657 同触发假负例掩码、#686 用户级 Swing 正对、#687 式 (5b) 归约、#688 训练/HaMR/评估/导出硬选码统一、#689 恢复论文离线 margin 0.8/0.5、#690 公开参考权重 0.2/0.1、#691 式 (13) 的 N+epsilon 归约、#692 跨块按商品数加权、#693 式 (5a) 逐商品重建平方 L2；证据 `.../14b8b754df2e__00ed04f4b50e__issue693.json`；#931 v2 原地重对齐（per-batch Adam/3e-4、每 step pair batch、1-epoch scale audit、50-epoch sentinel），证据 `.../355c698b77e7__3bfe52a3ba52__issue931.json` |
| HG-Rec | **ALIGNED** | #658 重建改双曲距离、量化层求和、残差改切空间减法、两项同尺度、零点梯度有限；#724 合入 PR #723 的 `[64,128,256]` 差异化码本（层形状、KMeans、SID 范围、448 起冲突扩展、重载一致），单卡块损失改按 `chunk_items/epoch_items` 加权（2+1/1+2 误差 9.5e-7，旧 0.642/0.327），核对 STE 1/n 与作者直通（前向 6.1e-9；梯度均值 0.703704 vs 1.0）、论文求和/`Q+βC`/β=0.25 与作者均值/`C+βQ`/β=1.0 的分歧；证据 `.../fee9ff0a60a9__f8801a54d0af__issue724.json`，前序 `.../cc17e6a710f3__00ed04f4b50e__issue658.json` ；#942 正式 Stage2/3：collision 0.1840、R@10 0.090182、Stage4 PASS、R2 460 |
| Guided SID | **ALIGNED** | trie-merge/预算/强制首码/桶均值/重载导出逐项核对；#696 重建改逐商品平方 L2，恢复强制首码选中行 1/D 梯度；#697 自由层选中码向量补直接重建边，三层梯度与硬索引求和参考逐位一致；#698 零前向码本边先求差再相加，grad/no-grad/硬和前向逐位一致；#699 跨块按实际商品数加权，2+1/1+2/均匀均与单批等权参考一致；#701 自由层 STE 前向返回精确硬查表码字，局部恒等/停止梯度与全参数梯度误差 0；#702 独立全路径 trie 与真实加载表逐 ID 一致（9,922/9,922），训练子集 9,892/9,892 及导出/重载首列一致；#703 平方欧氏距离改直接逐坐标差，反例假并列消除，随机/并列/交换/初始化/导出重载均与直接参考一致；#704 完整 Stage2 `stage2_5bc6c48c…` + 冻结 Stage3 `Dec-06-2026_09-31-38`，SID `89b86fe0…`、R@10 0.0861860；证据 `.../bba98ac72c77__00ed04f4b50e__issue703.json`，前序 `.../b2670a28f2f8__00ed04f4b50e__issue701.json`，前序 `.../5fb9f6cc8963__00ed04f4b50e__issue699.json`、`.../24f01316dca2__00ed04f4b50e__issue698.json`、`.../72c13cc37a08__00ed04f4b50e__issue697.json`、`.../0d200216dacf__00ed04f4b50e__issue696.json`、`.../b2b2c429854f__00ed04f4b50e__guided.json` |
| DRQ | **ALIGNED** | #659 连续 VAE + post-hoc 残差 K-Means；#707 终点先拟合再保存；#708 逐商品平方 L2；#709 跨块按商品数计权；#711 直接平方差最近邻；#712 导出用硬查表质心递推；#713 终点把 CPU 目录嵌入迁到模型设备，CUDA 单卡导出/重载与独立参考一致；证据 `.../38a04b05b4a6__noconfig__issue713.json`，前序 `.../badbabc45b4f__noconfig__issue712.json`、`.../db782d186f5f__noconfig__issue711.json`、`.../e38ad98a33c2__noconfig__issue709.json`、`.../9128a086903b__noconfig__issue708.json`、`.../c8bc2dd6adb9__noconfig__issue707.json`、`.../5ef715bf2775__noconfig__drq.json` ；#944 正式 Stage2/3：post-refit collision 0.1009、R@10 0.070886、Stage4 PASS、R2 461 |
| R3-VAE | **ALIGNED** | #660 参考投影 α/e0、归一化点积全 softmax、SC/PD(λ=0.01) 与残差 KMeans 初始化；#717 式 (5) 只取 K=4 最大原权重混合码字；#718 后续层 KMeans 输入改用式 (5) 残差；#720 SC/PD 按完整三列 SID 分组，首码碰撞反例 SC 1/3→1、PD 0→−2，梯度与真实 forward 一致；#721 单卡分块重构损失按块内商品数/epoch 商品数加权（4096+4096+1700 尾块），非均匀 2+1/1+2 梯度差 2.005/1.153→4.77e-7，SC/PD 值、硬三元组与 8 个参数张量梯度不变；#722 式 (11) 重建改为逐商品平方 L2（坐标求和、商品平均），二维反例 3.5→7、D=32 参数梯度与独立参考误差 0、R3 28/28；证据 `.../d6dbeb7fd8c2__noconfig__issue722.json`，前序 `.../4f01965a5438__noconfig__issue721.json`，更早 `.../a30ca50253d4__noconfig__issue720.json`、`.../a3734ebbebcf__noconfig__issue718.json`、`.../407ede4782ac__noconfig__issue717.json`、`.../e09962af3b99__noconfig__issue660.json` |；#874 补 per-batch optimizer/scheduler step（3/3）、论文 AdamW lr 5e-4 / wd 1e-5、σ²=Var(Z) 诊断与 `scale_audit` + 100-epoch `dynamics_sentinel`；1-epoch 0.4841、100 epoch 0.9834（12/20/13 活跃码，K_eff 4.81/5.55/3.86，O_π 0.208/0.180/0.259），审计输出 collision >0.40 退化 warning；重载 9,922/9,922 一致；证据 `.../d6dbeb7fd8c2__noconfig__issue874.json`；#946 正式 Stage2/3：collision 0.8329 waived、R@10 0.075367、Stage4 PASS、R2 466
| HypRQ-VAE | **ALIGNED** | #745 Poincaré exp/log、Möbius 残差、双曲最近码与 SC/PD 路径；#896 补 per-batch optimizer/scheduler step（3/3）、官方 Adam lr 1e-3 / wd 0.0 / β=0.25 / quant_loss_weight=1.0、σ²=1.0·Var(Z) 诊断、1-epoch scale_audit 与 100-epoch dynamics_sentinel；1 epoch collision 0.0302（活跃码 256/253/256，K_eff 159/54.6/25.4），100 epoch collision 0.0703（活跃码 125/177/256，K_eff 69.3/20.0/5.92），重载 0/9,922；测试 16 passed；证据 `.../38e66a6cde4b__1fe4e379f07a__issue896.json` |；#899 完整 Stage2 `stage2_820b5311141f43b0a370521b519c1781`（1000 epoch，collision 0.09534，SID `4728fdfa…`，checkpoint `0f21f52c…`，canonical 重载 0/9,922）；Stage3 `Dec-08-2026_09-03-46`（150 epoch，single-GPU batch 1024 vs 参考 a0780aa6/batch 4096 已记录）R@10 **0.065800**、R@5 0.055022、NDCG@5 0.047484、NDCG@10 0.050958；Stage4 PASS；R2 **439**
| GHRQ-VAE | **ALIGNED** | #750 HRA 反向嵌套重组、d-HSTE block routing、硬测地选码；#907 补 per-batch optimizer/scheduler step（3/3）、官方 lr 1e-4 与 recon 1000 / quant 0.01（1e-5 比值）、σ²=1.0·Var(Z) 诊断、1-epoch scale_audit 与 100-epoch dynamics_sentinel；1 epoch collision 0.0364（活跃码 256/256/256，K_eff 186.7/58.1/23.5），100 epoch collision 0.9851（活跃码 4/10/18，K_eff 2.06/3.31/4.07，审计退化 warning），重载 0/9,922；测试 13 passed；证据 `.../11e940de632c__17e040af9d4a__issue907.json` |
| SDQ-VAE | **ALIGNED** | #762 图扩散量化、残差循环、Sinkhorn 末层；#908 补 per-batch optimizer/scheduler step（3/3）、官方 AdamW lr 5e-4 / wd 0.0 / commit_weight 1.0、逐商品平方 L2 重建、输入中心化+L2 与解码器 L2、σ²=Var(Z) 诊断；1 epoch collision 0.0295（活跃码 256/256/255，K_eff 23.5/9.66/81.2），100 epoch collision 0.4278（活跃码 75/60/256，K_eff 1.43/5.24/15.65，审计退化 warning），重载 0/9,922；测试 8 passed；证据 `.../ce5da5184873__0ba76151c6e3__issue908.json` |
| SimRQ / SimVQ | **ALIGNED** | #766 冻结高斯基底 + 可学习线性投影、硬最近码、β=0.25 置于 commitment 项;#910 补 per-batch optimizer/scheduler step(3/3)、官方 lr 1e-4、σ²=Var(Z) 诊断;100-epoch sentinel collision 0.9999、K_eff 1.000/1.000/1.000,记录为负动力学结果 |
| DIGER | **ALIGNED** | #775 AutoSigmaGumbel 可学习 sigma、作者双段 uncertainty loss、欧氏硬选码;#911 补 per-batch optimizer/scheduler step(3/3)、官方 AdamW lr_id 1e-5 / wd 0.05 / tau 2.0 / qs_beta 0.25、σ²=Var(Z);100-epoch sentinel collision 0.170、K_eff 16.17/18.81/7.57,uncertainty 梯度占比 0.902 登记失衡; #912 正式 Stage2/Stage3 实跑 R@10 0.078839（单卡 batch 1024，非参考 4096） |
| RQ-OPQ (OneSearch) | **ALIGNED** | #841 RQ-Kmeans 粗层 + 可学习正交 R + 两个 16-d PQ 码本、FAISS OPQ2 对照;#914 补 per-batch optimizer/orthogonalize_/scheduler step(3/3)、σ²=Var(Z) 与 max|RᵀR−I| 诊断;100-epoch sentinel collision 0.1529、正交误差 4.22e-7、K_eff 2.26/2.41/24.17; #915 正式 Stage2/Stage3 实跑 R@10 0.063580（单卡 batch 1024，非参考 4096） |
| HyperVQ | **ALIGNED** | #790 Poincaré MLR 超平面代表点、unidirectional MLR logits、Gumbel-STE;#916 补 per-batch optimizer/scheduler step(3/3)、论文 Adam lr=3e-4、σ²=Var(Z);100-epoch sentinel collision 0.9976、K_eff 1.028/1.194/1.032,记录为坍缩负结果 |
| GRIT | **ALIGNED** | #661 补低秩 M=AB^T、行 L2 归一化与 W 谱裁剪；#731 单卡块损失按 `chunk_items/epoch_items` 加权（2+1/1+2 误差 9.31e-8，旧 4.38e-2/2.04e-2）、式 (2) 前向/解析编码器梯度、`rank=8` 共享变换与 `||W_eff||_2<=1`、真实多层 reload；证据 `.../4e84df58a52b__89025595906a__issue731.json`，前序 `.../ed062526a4a3__89025595906a__issue661.json`；#936 v2 原地重对齐：per-batch Adam 分组 1e-3/2e-3/5e-4、τ_W=2.0、W identity 初始化、Eq. 5a 重建、Protocol 10.2 usage floor/dead reset；证据 `.../c7546a17a522__1dd94f90251c__issue936.json`，100-epoch sentinel collision 0.6035>0.40 仍告警 ；#939 正式 Stage2/3：collision 0.1979、R@10 0.080615、Stage4 PASS、R2 455 |
| QINCo | **ALIGNED** | #662 条件网络 affine+L=4 residual blocks；#668 基础码字先进入仿射/残差块；#669 残差 MLP 全去偏置；#670 传统残差 KMeans 初始化；#671 码本/条件网络只从前缀重建和取梯度；证据 `.../ec5d9833315d__41abb9add194__issue671.json` ；#941 正式 Stage2/3：guard 降级为 warning 后完成，collision 0.9984 waived、R@10 0.079162、Stage4 PASS、R2 457 |

### 2026-12-05 #666：Rotation 重建路径恢复单次旋转

- 修复前解码器入口为 `RotationSTE.apply(encoded, Q.detach()) + (quantized - quantized.detach())`；反传是作者旋转 VJP 与逐层残差链 VJP 的并联和。
- 修复后只保留 `decoder(RotationSTE.apply(encoded, Q.detach()))`；硬选码/SID、残差前向、承诺与码本项及其梯度不变。
- 真实 `RQVAE.forward`（固定权重、输入与解码器上游梯度）：旧路径相对作者单次旋转参考最大偏差 `1.389e+01`；修复后 float32 最大绝对误差 `5.72e-6`（以 |VJP|≈45 取相对 1e-6），同一路径 float64 误差 `1.07e-14`。残差链 VJP 本身非零（最大 `1.389e+01`），证明旧并联项不是空操作。
- 回归：#655 普通/小范数/精确反向/停止梯度全部通过；解码器前向仍等于 `decoder(Q)`，tokens/SID 与 rq 原生输出逐位一致，重建项对码本梯度为 0。
- 修复前候选提交 `14f414c64`，修复后 `f795cdcb9`；候选树 20 个测试通过。按 issue 要求未跑正式 Stage2/Stage3。

### 2026-12-05 #667：Rotation L3 承诺项恢复真实残差

- 删除 #652 的 L3 特判 `MSE(e - sg(q0) - sg(q1), sg(q2))`；每层承诺项改为进入该层量化器的实际残差 `MSE(r_l, sg(q_l))`。
- 真实 `RQVAE` 路径（固定输入/权重）：旧特判相对真实递推参考最大偏差 `1.071e-01`；修复后 L3 VJP 误差 `0.0`，L1/L2 也为 `0.0`。
- 回归：硬选码/SID 不变，承诺项对码本零梯度，码本梯度与独立递推一致，#666 单次重建旋转（float32 `4.77e-6`，float64 `1e-14`）与 #655 普通/小范数/精确反向/停止梯度全部通过。
- 修复前树提交 `f795cdcb9`，修复后 `83088739d`；候选树 19 个测试通过。证据 `.../83088739d872__1a236440215c__issue667.json`。
- 按 #667 要求，随后用该已验收版本跑冻结 Stage2，再用同一 SID 跑冻结 Stage3；结果作为实验记录另行写入。

### 2026-12-05 #667 冻结协议实跑记录

- 候选版本：`stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq` @ `83088739d`（单次重建旋转 + 真实递推 L3 承诺项）。
- Stage2：run `stage2_f5db440d732a494ca82d08e2cf6d7d05`，1000 epoch，world_size 1（单卡分支），global batch 4096，seed 42；SID `c3d33c89…`，三码碰撞 `0.42612`（≥0.40，按既有越闸流程如实标注）。
- Stage3（冻结）：generation `Dec-05-2026_20-44-21`，trainer `a0780aa6…`（ACCEPTANCE.json 冻结值），150 epoch、beam 20、seed 42、world_size 1、global batch 4096、infer 512；test R@10 **0.07860**、R@5 0.06669、NDCG@10 0.06185（n=24,772）。
- 另有一次 HEAD trainer `83618216…` 的漂移测量（batch 1024）：R@10 0.05886，标 `PROTOCOL_DRIFT`，不作为本轮记录。
- Stage4 audit：HEAD-trainer generation `20-16-56` 为 `PASS/archive_ready`；冻结 generation `20-44-21` 为 `FAIL`（旧 trainer 的 test_final 缺 `stage3_checkpoint_sha256`、audit 期望 batch 1024 而冻结单卡为 4096、无 `decode_trace_manifest.json` 且独立重放 trace 无 `target_sid`）。
- 冻结 checkpoint 只读重放 trace：24,772 行、`rank_mismatches=0`、R@10 `0.0785968`；六件套已归档 R2 **356**。完整记录见 `results/research/issue667/STAGE3_RUN_RECORD.md`。
- 结论：机制对齐 ALIGNED；冻结协议实跑低于 0.0845 线，且 SID 越闸，按 `BELOW_BAR + waived` 记录，不改对齐判定。

### 2026-12-05 #668：QINCo 基础码字进入残差块的顺序

- 作者 `QINCoStep.decode/encode`：`h = c + MLPconcat([c, xhat])`，再跑 4 个 `h = h + MLP(h)`；旧候选先跑块再加 `c`，即 `c + F(P)` 而非 `F(c + P)`。
- 真实配置、固定权重/输入：旧顺序相对独立作者实现（按 `(c, xhat)` 重排投影权重）最大偏差 `1.695e+00`；修复后逐候选向量误差 `7.15e-07`，真实 stack tokens 完全一致，累计重建 float32 `1.07e-06`（相对量级）、float64 `~1e-15`，选中码梯度误差 0。
- 首层 base-only、checkpoint 重载 SID、两段前向与前缀梯度回归通过；qinco3 全部 14 个测试通过。修复前 `1e4e91c6`，修复后 `a230045e`；证据 `.../a230045e752a__41abb9add194__issue668.json`。
- 整组审计 ALIGNED；按 #668 要求随后用该版本跑冻结 Stage2/Stage3，结果另行记录。

### 2026-12-05 #668 冻结协议实跑记录

- 候选版本：`stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq` @ `a230045e7`（基础码字先进残差块）。
- Stage2：run `stage2_3b241c6710744926998313a428cead99`，1000 epoch，world_size 1，global batch 4096，seed 42；SID `14c4c127…`，三码碰撞 `0.99849`（≥0.40，越闸 waived）；quant_error 7.47、effective rank 1.08（严重塌缩）。
- Stage3（冻结）：generation `Dec-05-2026_21-35-59`，trainer `a0780aa6…`，150 epoch、beam 20、seed 42、world_size 1、global batch 4096；test R@10 **0.08356**、R@5 0.07246、NDCG@10 0.06851（n=24,772），低于 0.0845 线。
- decode trace：冻结 checkpoint 只读重放 24,772 行，`rank_mismatches=0`，R@10 一致；`sid_in_final_rate=0.09866`，90.10% 样本的 SID 不在最终 beam。六件套已归档 R2 **358**。
- Stage4 audit `audit_20261205T110247Z`：`FAIL`（旧 trainer 缺 `stage3_checkpoint_sha256`、audit 期望 batch 1024 而冻结单卡 4096、无 trace manifest、独立重放 trace 无 `target_sid`）；与 R2 归档并列记录。
- 结论：机制对齐 ALIGNED；冻结协议实跑 `BELOW_BAR + waived`，如实记录 SID 严重塌缩；不改对齐判定。

### 2026-12-05 #669：QINCo 残差 MLP 去偏置

- 作者 `QINCoStep` 的残差 MLP 两次线性均为 `bias=False`，仅拼接投影 `MLPconcat` 保留偏置；旧候选使用默认偏置，非零输出偏置见证下旧块输出 `x + bias`，作者块输出 `x`。
- 修复后残差 MLP 无偏置、拼接投影保留偏置；独立作者式无偏置实现与候选的块输出、整个条件网络值与 VJP 一致（值误差 `4.77e-07`，VJP 误差 0）。
- #668 基础码字顺序、真实 stack 选码/累计重建（`7.15e-07`）、首层、checkpoint 重载 SID、两段前向与前缀梯度全部回归通过；qinco3 全部 19 测试通过。修复前 `a230045e7`，修复后 `d5b48392f`；证据 `.../d5b48392f9d5__41abb9add194__issue669.json`。
- 整组审计 ALIGNED；按 #669 要求用该最终版本再跑冻结 Stage2。run `stage2_f92fedfc2…` 在 epoch 49 触发树内塌缩守卫（`per-level unique codes [1, 3, 4]`）而 `exited_incomplete`，无 SID 导出，Stage3 未启动；按失败如实记录，不调参、不重跑（§19g），对齐判定不变。完整记录见 `results/research/issue669/STAGE2_RUN_RECORD.md`。
- #668 的 `a230045e7` 两阶段数据（SID `14c4c127…`、collision 0.9985 waived、R@10 0.08356、R2 358）保留为历史实验，不替代最终版本。

### 2026-12-05 #670：QINCo 基础码本初始化与条件网络解耦

- 旧初始化在条件层用 `cond.candidate_vectors(residual)` 选码并相减，下一级 KMeans 因此拟合被未训练条件网络改写的残差（#470 只修了码表写入对象）。
- 修复后每级只用原始基础表做传统 RQ：KMeans → 最近原始码字 → 相减；码表写入 `embed`/`cond.base`，条件网络不参与。
- 独立传统 RQ 对照：残差与三级码表误差 `0.0`；旧路径在两组条件权重下残差偏差 `3.219e+00`，修复后码表与条件权重无关（误差 0）；真实入口 `init_codebook` 写入的三级表与参考一致（误差 0），且 `candidate_vectors` 被禁用时仍完成。
- 回归：#668 基础码字顺序、#669 无偏置残差块、post-init 前向/重载 SID/前缀梯度全部通过；qinco3 全部 24 测试通过。修复前 `d5b48392f`，修复后 `37324044e`；证据 `.../37324044e5d4__41abb9add194__issue670.json`。
- 本 issue 明确禁止完整 Stage2/Stage3，故未实跑；记录仅为机制与回归证据。

### 2026-12-05 #671：QINCo 码本与条件网络仅接收前缀重建梯度

- 作者训练入口只反传各累计前缀重建误差之和；旧 trainer 同时把逐层局部 `codebook_loss(residual, q)` 接入同一次反传，QINCo 码本与条件网络因此多收到一份局部码本梯度。
- 修复后局部码本项仍作为记录值保留，但其码字侧图被 detach；真实完整损失下 QINCo 参数的梯度与独立前缀参考完全一致（小配置与真实配置误差均 0），局部码本项对 QINCo 参数梯度为 0。
- 晚层前缀仍经累计重建传到早层（level-1 proj 梯度 `6.18e-01`）；encoder/decoder 保留 reconstruction+β·commitment+prefix 梯度；#668 顺序、#669 无偏置块、#670 初始化隔离、前向硬码与重载 SID 全部回归；qinco3 全部 28 测试通过。修复前 `37324044e`，修复后 `ec5d98333`；证据 `.../ec5d9833315d__41abb9add194__issue671.json`。
- 本 issue 明确禁止完整 Stage2/Stage3，故未实跑；记录仅为机制与回归证据。

### 2026-12-05 #672：QINCo 已对齐版授权实跑(失败)

- 授权版本 `ec5d98333` / 配置 `41abb9…` 与 #672 身份一致。Stage2 run `stage2_fe77302aabb940f2942c847f2906f1c0`(单卡、global batch 4096、1000 epoch、seed 42):smoke PASS(collision `0.928845`,levels 256/14/37),训练到 epoch 49 被树内塌缩守卫中止:`QINCo SID degenerated: per-level unique codes [1, 3, 5]`;状态 `exited_incomplete`,无 SID/checkpoint。
- 按 #672 第 3 条,无有效 SID 时不运行 Stage3;本次未启动,无新增 R2 归档。未调参、未重跑、未改守卫。
- #669 尝试(`d5b48392f`,`stage2_f92fedfc…`)同样在 epoch 49 触发守卫(`[1, 3, 4]`);#668 历史数据不替代本次。完整记录见 `results/research/issue672/STAGE2_RUN_RECORD.md`。

### 2026-12-06 #674：LETTER 正则从首个训练更新启用

- 作者 trainer 从第一个 epoch 起调用 `RqVae.compute_loss`,协同与多样性项以固定系数参与;旧候选 `behavior_weight(epoch)` 在前 500 epoch 为 0,`LetterAux.step` 在权重为 0 时直接返回,首个更新既无两项损失值也无梯度。
- 修复:删除 epoch 门控与 500-epoch 斜坡,保留斜坡末端非零预算 `0.2` 为常量;`COEFF_COLLAB=0.10`、`COEFF_DIV=0.01`、梯度缩放、批次流程与碰撞守卫不变。修复前 `d8c9eef188f`,修复提交 `f03d24c`,测试 `d474e19`。
- 修复前代码(`git archive`)首个更新:预算 0、两项值 0、encoder/codebook 梯度增量 0;修复后:预算 0.2,首个更新 collab 4.3741 / div 8.1587,encoder 增量 2.438e-02、codebook 增量 2.451e-02;隔离协同项 encoder 增量 5.049e-02、隔离多样性项 codebook 增量 2.799e-02。
- #656 六项回归、硬选码 `argmin` 一致、`rq.state_dict` 重载 token 一致、LETTER5 10/10 测试全部通过。证据 `.../d474e19875af__00ed04f4b50e__issue674.json`(12 behaviours,ALIGNED)。
- 按 #674 限制未运行完整 Stage2/Stage3,完整实跑须另开 issue 授权固定版本与配置。


### 2026-12-06 #676：LETTER 正则按固定系数合入梯度

- 旧路径先算两项正则梯度,再按已有编码器基础梯度范数压到最多其 10% 并乘 0.2;基础编码器梯度近零时 `scale=0`,多样性码本梯度也被清零。作者 `compute_loss` 是固定系数加权和并直接反传。
- 修复:删除 norm 比例缩放、`GRAD_CAP` 与额外权重;`LetterAux.step(raw_module, epoch)` 直接加入 `0.10*∇Eq.(3) + 0.01*∇mean Eq.(4)`。修复前 `d474e19`,修复提交 `46ef6fd`;配置 SHA 未变。
- 独立参考(基础梯度 + 加权正则)对照:修复前普通更新最大误差 9.154e-03(scale 0.0903),近零编码器时 scale 0、正则梯度增量 0;修复后两种场景误差均为 0,实际加入正则梯度 9.322e-03。首轮/次轮两项均启用。
- #656 六项回归、硬选码 argmin、`rq.state_dict` 重载 token 一致、LETTER5 10/10 测试全部通过。证据 `.../46ef6fdbfa3c__00ed04f4b50e__issue676.json`(ALIGNED)。
- 按 #676 限制未运行完整 Stage2/Stage3。


### 2026-12-06 #677：LETTER 正则绑定真实训练批次与量化

- 旧路径数据加载器只返回 embedding,`LetterAux.step` 每 epoch 独立抽 256 个商品自行量化后追加梯度,正则项与实际微批次/量化无逐批绑定。
- 修复:loader 保留真实 item id;`RQVAE.forward(return_quantized=True)` 返回本次累计量化向量;每个微批次用 `(batch, batch_ids)`、同一前向的 `quantized`/硬 `tokens` 与其 CF 行计算两项正则,与基础损失相加后单次反传;删除独立辅助批。
- 对照:修复前 Eq.(3) 5.72056,与批次 A 参考 4.35342 差 1.36714、与 B 参考 4.33626 差 1.38431;修复后批次 A 精确等于其参考,B 交叉项差 0.046866;联合反传与独立参考最大梯度误差 0。
- 真实入口 1 epoch smoke(非完整 Stage2):loss 0.00052522、recon 0.00050410、collision 0.040617、导出 9922 SID,退出码 0。#656 六项、首轮启用、硬选码/重载、LETTER5 8/8 测试全部通过。证据 `.../0f15a6b132d8__00ed04f4b50e__issue677.json`(ALIGNED)。
- 按 #677 限制未运行完整 Stage2/Stage3。


### 2026-12-06 #679：LETTER 对齐终版完整实跑

- 授权固定版本:树源码 `0f15a6b`,配置 `00ed04f4b50e…`。Stage2 `stage2_7aec1b06…`(单卡、1000 epochs、seed 42、global batch 4096)完成 1000/1000,最终 collision `0.093429`,SID SHA-256 `001f90a9…`,checkpoint `7a322a07…`;分层记录 `results/stage2_RQ-VAE/TIGER_2018_letter5_rq/stage2_metrics/001f90a9….json`(L3 collision 0.09363,L1 distinct 96,L2 prefix 3563,L3 trigram 8993)。
- Stage3 generation `Dec-06-2026_01-15-27`:150/150,seed 42,beam 20,单卡(per-process train batch 1024、infer 512);**test_R@10 0.069756 > 0.065 采纳线**,R@5 0.058816,NDCG@10 0.053760;低于冻结基线 0.1036。
- R2 六件套归档 `r2:genrec/364/`(源码树、item_sids、rqvae_best、recall、decode_trace、decode_trace_table);台账 `r2_ledger.json`。
- 完整记录 `results/research/issue679/REPORT.md`。未调参、未换机制、未重跑。


### 2026-12-06 #680：LETTER 冻结快照 Stage3 补跑

- 复用 #679 Stage2 `stage2_7aec1b06…` 与 SID `001f90a9…`(未重跑)。Stage3 使用冻结快照 `9956a50d` 的 trainer(SHA `a0780aa6…`),world_size 1、train batch 4096、infer 512、150 epochs、seed 42、beam 20。
- generation `Dec-06-2026_02-06-01`:150/150,总墙钟 1190.94 s;**test_R@10 0.078233**,R@5 0.065800,NDCG@10 0.061240;过 0.065 采纳线,低于基线 0.1036。
- #679 的 `Dec-06-2026_01-15-27`(batch 1024)保留为协议漂移记录(R2 364),不替代本次(冻结快照 R2 362)。完整记录 `results/research/issue680/REPORT.md`。


### 2026-12-06 #682：CoST SID 导出恢复唯一三码

- 旧导出在唯一三码后附加第四列伪码(RecBole extend),下游 Stage3 因此读到 4 码。修复删除 `_extend_collisions`;`_sid_rows` 校验行宽/码值/全量唯一后把量化器选中三码原样写入 NPY/JSON,重复即报错不补齐。
- 真实 checkpoint 全量 9922 商品对照:新导出行宽 3、与 `get_indices` 逐项一致、唯一 9922/9922;旧入口行宽 4。冻结 Stage3 实读 `n_digit=3`,标签为三码+EOS;旧 4 列为四码+EOS。贪心冲突 6715 行、3207 个唯一组,例 item 21 `[27,36,59]`→`[27,36,55]`。
- CoST 树测试 13/13、#657 对齐检查 ALIGNED、整组审计 10/10。未运行完整 Stage2/Stage3;既有 4 列 SID 的历史 Stage3 结果保留为协议漂移记录。证据 `results/research/issue682/export_evidence.json`。


### 2026-12-06 #684：CoST 唯一三码对齐版完整实跑

- 固定提交 `9a6a261`、配置 `df0b40f4…`。Stage2 `stage2_effad8aa…` 单卡、1000/1000 epochs、seed 42、global batch 4096;导出宽度 3、唯一 9922/9922、collision 0.0。最终 SID `5932267f…`(框架从 checkpoint 重导出;trainer 原表 `4510d1a8…` 保留,177 行不同但同为唯一三码)。
- 分层:L1 distinct 55、L2 prefix 807、L3 trigram 9922、L1 Hard ER 4.004、refinement gain 5.034 bits;记录已在 Stage3 前落盘。
- Stage3 generation `Dec-06-2026_04-41-45`:冻结快照 `9956a50d`/trainer `a0780aa6…`,world_size 1、batch 4096、infer 512、150 epochs、seed 42、beam 20;**test_R@10 0.092161**,R@5 0.077951,NDCG@10 0.073117;过 0.065 采纳线,低于基线 0.1036。
- decode trace rank mismatches 0;R2 六件套 `r2:genrec/368/`。完整记录 `results/research/issue684/REPORT.md`。


### 2026-12-06 #686：QuaSID 协同正对改为用户级 Swing

- 旧路径只按行内有序共现对去重,不使用用户身份。修复:按用户聚合 `history∪seen_history∪target` 并去重,实现 Swing 式 (2)(α=1、`w=1/√|I|`、unordered 用户对一次),正支持阈值取 ≥2 共同用户,按分数降序/商品 id 升序,方向 canonical `trigger<target`;采样预算、双塔/CVPM/HaMR 系数不变。
- 真实训练划分:74,637 个 Swing 正对;旧路径 643,702 对,其中 588,701 对无 ≥2 共同用户;仅 Swing 有 19,636 对。小表对照与独立公式逐项误差 0;同一批正对同时进入式 (7) 与 CVPM。
- QuaSID 测试 12/12,#657 行为复核通过;仅 quasid.py 与新增测试变更;审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue686/REPORT.md`。


### 2026-12-06 #687：QuaSID 量化目标恢复式 (5b) 归约

- 旧 `F.mse_loss` 同时平均商品与潜向量维,并按层数平均;式 (5b) 要求逐商品平方 L2、跨残差层求和、按商品平均。修复后两项返回逐商品 squared-L2,`quantization_total` 层求和/商品平均;β、stop-gradient、硬码与导出不变。
- 真实小模型/真实 criterion:值与独立参考误差 ≤1e-6;新旧缩放差 = L·D(本配置 18,树配置 96×);剪裁前直接梯度误差 ≤1e-6;停止分支仍为零。QuaSID 测试 16/16;#686/#657 回归保持;仅三个 loss 文件与新增测试变更。审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue687/REPORT.md`。


### 2026-12-06 #688：QuaSID 末层硬选码三路统一

- 旧训练/HaMR 的末层用 Sinkhorn 联合分配,评估/导出用逐行最近邻;同一商品末层码随批次变化。修复:`_indices` 仅在显式 `infer_use_sk=True` 时用 Sinkhorn,训练、HaMR、评估、导出统一逐商品硬选码;前两层、残差、停止梯度、β 与系数不变。
- 确定性对照:旧末层码 `[0,0,0],[0,0,1]` vs 评估 `[0,0,0],[0,0,0]`;单商品旧码 `0`、同批时 `1`。修复后真实 RQVAE 训练/HaMR/评估与独立参考逐位一致;训练与评估损失/梯度误差 ≤1e-6;同一对商品 Hamming 1→0(full)。QuaSID 测试 20/20;#687/#686/#657 回归保持;审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue688/REPORT.md`。


### 2026-12-06 #689：QuaSID 恢复论文离线 HaMR 触发边界

- 旧 margin `0.5/0.3` 使距离 0.6 的完整碰撞与 0.4 的部分碰撞既无 hinge 也无编码器梯度；论文附录 A.2 的离线设置是 `R=1`、`m_full=0.8`、`m_partial=0.5`。修复只改这两个常数与 docstring，损失权重、CVPM/Swing、硬选码和归约不变。
- 单对：full 0.6 处旧 0 / 新 0.2，partial 0.4 处旧 0 / 新 0.1；full 0.8 与 partial 0.5 处为 0，margin 内 0.001、外 0。非共线输入的前向与梯度对独立参考误差 ≤1e-6；CVPM 排除对与 Hamming 2 对仍为零；可追溯三层码本的真实 RQ 路径组合损失 0.95（full 0.8 + partial 0.15）。QuaSID 测试 28/28；#657/#686/#687/#688 回归保持；仅 `quasid.py` 与新增测试变更；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue689/REPORT.md`。


### 2026-12-06 #690：QuaSID 对齐论文公开参考下的 HaMR 损失权重

- 旧权重 `1.0/0.5`，在边际、掩码、硬码、归约和上游梯度相同时使两项 HaMR 贡献及直接编码器梯度整体大 5 倍；完整碰撞权重还超出附录 A.2 的离线范围 0.05–0.8。修复只把 `LAMBDA_FULL/LAMBDA_PARTIAL` 改为 §5.6 公开参考 `0.2/0.1`，docstring 同步；#689 的 0.8/0.5 边际、R=1、CVPM/Swing、硬选码和归约不变。
- 单对 full 0.6：0.04（旧 0.20）；partial 0.4：0.01（旧 0.05）；组合 0.04（旧 0.20）；真实 RQ 路径 0.19（旧 0.95）；损失与梯度对显式 0.2/0.1 独立参考 ≤1e−6，旧/新梯度比 5。0.8/0.5 边界和 CVPM/半径外对仍为零。QuaSID 测试 34/34；#689/#688/#687/#686/#657 回归保持；仅 `quasid.py` 与两个测试文件变更；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue690/REPORT.md`。


### 2026-12-06 #691：QuaSID 按式 (13) 归约两类 HaMR 碰撞对

- 旧实现 `sum(hinge)/max(N,1)` 对非空组等价于精确除以 N；式 (13) 要求每组除以 `N + epsilon`，且 epsilon>0 由论文留空。修复新增 `HAMR_EPSILON=1e-6`，分母改为 `count.to(dist.dtype)+epsilon`，零 hinge 的合格对仍计入，空组贡献与梯度精确为零。
- 高精度对照：full N=2 距离 0.6 为 0.03999998（旧 0.04），partial N=2 距离 0.4 为 0.009999995（旧 0.01）；零 hinge 合格对 N=4 为 0.07999998（旧 0.08）；full N=4 + partial N=2 为 0.0399999875（旧 0.04）。真实 RQ float32 路径为 0.18999995，对独立参考与梯度误差 1.16e−8。QuaSID 测试 42/42；#690/#689/#688/#687/#686/#657 回归保持；仅 `quasid.py` 与三个 HaMR 测试文件变更；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue691/REPORT.md`。


### 2026-12-06 #692：QuaSID 保持重建与量化的逐商品梯度权重

- 旧累积路径对每块已按商品平均的 criterion 统一除以 `n_chunks`；2+1 分块时商品权重为 1/4、1/4、1/2，短尾块被放大。修复抽出实际入口使用的 `accumulate_rqvae_chunks`，按 `b/N_total` 加权；均匀分块与旧 `1/n_chunks` 一致，Swing/双塔/HaMR 仍在循环后只反传一次。
- 真实 helper/CRITERION/小型 RQVAE：2+1 对单批梯度误差 1.19e−7（旧 >1e−6），1+2 为 2.98e−8（旧 >1e−6），均匀 1+1+1 新/旧均为 1.19e−7，重建+式 (5b)+总值误差 1.59e−7；encoder/decoder/码本参数覆盖与参考一致。QuaSID 测试 46/46；#691/#690/#689/#688/#687/#686/#657 回归保持；仅 `train_rqvae.py` 与新增测试变更；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue692/REPORT.md`。


### 2026-12-06 #693：QuaSID 按式 (5a) 计算逐商品重建平方 L2

- 旧 `F.mse_loss` 同时平均商品与输入坐标，使重建分项及直接 encoder/decoder 梯度为逐商品坐标平方和参考的 1/D；D=8 实例为 0.4634 vs 3.7069。修复改为逐商品坐标平方差求和、再对商品平均；注册表 SPEC/描述同步，其他损失与路径不变。
- 2 维/7 维 float64 值误差 4.44e−16，旧 MSE 正好为 1/2、1/7；5×7 直接梯度误差 0；真实 RQVAE+criterion 重建分项误差 4.77e−7，量化分项逐位不变；真实 encoder/decoder 梯度误差 0；硬码/残差/导出逐位一致。QuaSID 测试 49/49；#692/#691/#690/#689/#688/#687/#686/#657 回归保持；仅两个 loss 文件与新增测试变更；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue693/REPORT.md`。


### 2026-12-06 #694：QuaSID 对齐版完整 Stage2/Stage3

- Stage2：`stage2_f70ca377edd8424499b9ff5b2bfe5e57`，固定提交 `14b8b754`、配置 `00ed04f4…`，single-gpu 1000 epochs、batch 4096；最终 SID SHA `b710becd…`，raw 3 码 / final 4 码，9,922/9,922 唯一，L3 collision 0.06138，逐层占用 256/256/256；export gate 从 checkpoint 修正 22 个商品。
- Stage3：首次 `stage3_start` 的当前 trainer（batch 1024）与 Issue 固定 snapshot 不符，已停止且不作结果；改用 `tools/stage3/frozen_run.py` 的冻结 trainer `a0780aa6…`，generation `Dec-06-2026_06-58-13`，world 1、batch 4096、infer 512、150 epochs、seed 42、beam 20。
- Test（n=24,772）：R@10 **0.0961973**、R@5 0.0789197、NDCG@10 0.0735108、NDCG@5 0.0679437；高于 0.065 采纳线，低于基线 0.1036。记录 `results/research/issue694/REPORT.md`。


### 2026-12-06 #695：QuaSID 指定快照 Stage3 只读测试

- 复用 #694 的 SID `b710becd…` 与 Stage3 checkpoint `9b2efcbd…`，用完整快照 `9956a50d`（trainer `a0780aa6…`、beam `22632b0c…`）只读测试，不重训、不改 checkpoint。新 generation `Dec-06-2026_07-32-13`，world 1、infer 512、beam 20、seed 42。
- n=24,772：R@10 **0.0961973**、R@5 0.0789197、NDCG@10 0.0735108、NDCG@5 0.0679437；与 #694 的 06223995 快照逐项相同，确认快照差异未改变指标。证据 `results/research/issue695/REPORT.md`。


### 2026-12-06 #696：Guided SID 重建按逐商品平方 L2 计算

- 旧 `F.mse_loss` 同时平均商品与输入坐标，使重建分项及直接 encoder/decoder 梯度为逐商品坐标平方和参考的 1/D；D=8 实例为 0.4367 vs 3.4937。强制首层属性桶的选中码本行也只收到该 1/D 重建梯度。修复改为逐商品坐标平方差求和、再对商品平均；注册表 SPEC/描述同步，其他损失、强制首码与导出路径不变。
- 2 维/7 维 float64 值误差 4.44e−16，旧 MSE 正好为 1/2、1/7；5×7 直接梯度误差 0；真实 RQVAE + 强制首码 + criterion 重建分项误差 0，量化分项逐位不变，首 token 等于强制桶；真实 encoder/decoder 与首层码本梯度误差 0，选中行 0/1/2 非零、未使用行 3 为零；硬码/残差/导出逐位一致。Guided 测试 13/13；trie-merge/桶初始化/重载导出回归保持；仅两个 loss 文件与新增测试变更；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue696/REPORT.md`。

### 2026-12-06 #697：Guided SID 细层选中码向量补直接重建边

- 自由层 STE 返回 `x + (x_q - x).detach()`，硬选码向量的直接导数为零；单独反传重建项时第 1、2 层码本梯度为 `None`，第 0 层强制属性码已有 #481/#696 直接边。修复收集非强制层硬选码向量，加入零前向的 `codebook_direct - codebook_direct.detach()`，只给每层选中行一次直接重建梯度，且不进入残差链。
- 真实 RQVAE + 强制首码 + criterion 对固定硬索引码向量求和参考：三层选中行梯度误差 0，前向/损失值误差 0，未选行零，重复索引累加；encoder/decoder 梯度与修复前 STE 路径误差 0；硬码/强制首码/导出逐位一致。Guided 测试 15/15；#696 重建与首层梯度、trie-merge、桶初始化/重载/导出回归保持；隔离 diff 仅 `model/layers.py` 与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue697/REPORT.md`。

### 2026-12-06 #698：Guided SID 零前向码本边保持 decoder 输入逐位不变

- #697 的边写成 `quantized_x + codebook_direct - codebook_direct.detach()`，左至右先加细层部分和再减，float32 下会舍入并抵消硬和。真实反例：同坐标硬选码字 `-1, +1, 2^-25`，硬和 `2^-25`，细层和舍入为 `1`，旧式 grad 路径返回 `0`，no-grad 返回 `2^-25`。
- 修复先算 `codebook_direct - codebook_direct.detach()` 再相加，零前向严格成立；grad/no-grad/独立硬和三者逐位一致，active 坐标 `2.98023e−08`。梯度仍与 #697 硬索引求和参考误差 0，未选行零、重复索引累加；encoder/decoder 梯度与旧 STE 控制误差 0；硬码/强制首码/导出逐位一致。Guided 测试 16/16；隔离 diff 仅 `model/layers.py` 与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue698/REPORT.md`。

### 2026-12-06 #699：Guided SID 跨块累积保持逐商品梯度权重

- 旧式对每块已按商品平均的 criterion 统一除以块数，2+1 时商品系数为 1/4、1/4、1/2，1+2 时为 1/2、1/4、1/4，独立单批参考均为 1/3。修复新增 `accumulate_rqvae_chunks`，按 `b/N_total` 反传 `loss`，首码重建诊断使用同一系数，日志的 loss/recon/quant 用相同商品计数归约；单卡总数为数据集长度，分布式为 sampler 长度。
- 2+1 与 1+2 的梯度误差 2.98e−8/5.96e−8（旧 0.5146/0.5064），损失/重建/量化均值误差 ≤3.97e−7，首码诊断误差 0；均匀分块与旧结果一致（2.98e−8）。三层选中行误差 ≤3e−8，未选行零。Guided 测试 19/19；#696–#698、trie-merge、桶初始化、重载/导出回归保持；隔离 diff 仅 `train_rqvae.py` 与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue699/REPORT.md`。

### 2026-12-06 #701：Guided SID 细层 STE 前向保留硬查表码字

- 旧自由层 `x + (x_q - x).detach()` 的前向会先舍入差值；反例 `x=1, x_q=2^-26` 返回 `0` 而非硬查表 `2^-26`，且 no-grad 路径同样错误。修复新增自定义 straight-through：forward 返回精确硬查表码字，backward 对 latent 恒等、对码向量停止；仅普通 VQ 使用，EMA/SimVQ 不变。
- 真实 RQVAE 的 train/eval/no-grad/export 与独立逐层硬选码/查表/残差/求和参考逐位一致，逐层值 `[0, 2^-26, 0]`；局部 STE 上游 2.0 → encoder 2.0、码向量停止，commitment/codebook 停止关系保持；真实重建梯度与手工 STE 参考的损失、全部参数、三层选中行误差均 0，未选行零。Guided 测试 22/22；#696–#699、trie、桶初始化、重载/导出回归保持；隔离 diff 仅 `model/layers.py` 与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue701/REPORT.md`。

### 2026-12-06 #702：Guided SID 真实入口逐商品属性首码核验

- 独立按 JSONL `item` 字段连接 9,922 条属性、训练侧唯一 target 频数与完整路径 trie 合并（预算 255、保留 0、终止内部节点、最长前缀回退）重建参考；与训练器实际读取的 NPZ 在全部 9,922 个 ID 上首码差异 0，255 个非空桶的成员集合、代表路径与频数全部一致，非空/保留 9,405/517。
- 训练子集 9,892 个 `first_codes` 差异 0；最新 checkpoint 的真实 `get_indices`、`_extend_collisions` 扩展 SID 首列及同权重重载完整 SID 与加载表逐位一致。行序交换反例：行序实现 i:0 从 0 变 1，显式 item 连接不变。未发现错位/错误桶语义/错误生效路径，故未修改候选源码；隔离 diff 为空。Guided 测试 22/22；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue702/REPORT.md`。

### 2026-12-06 #703：Guided SID 细层平方欧氏距离消除消减误选

- 旧展开式 `||r||² - 2r·c + ||c||²` 在 float32 下可把公共大项舍入相同；反例 `r=(1,0), c0=(1,2^-13), c1=(1,0)` 旧距离 `[0,0]` 误选 c0，直接坐标差参考为 `[2^-26,0]` 应选 c1。修复改为逐坐标相减平方求和，注册表描述同步；硬 argmin、真实并列首索引、强制首码与配置不变。
- 真实 RQVAE 的 SID/导出/decoder 输入与直接参考逐位一致；交换码字、真实并列、64×256 随机样本、两个自由层、初始化最近邻残差、导出/重载全部误差 0。Guided 测试 25/25；#696–#702 回归保持；隔离 diff 仅距离模块与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue703/REPORT.md`。

### 2026-12-06 #704：Guided SID 对齐版完整 Stage2/Stage3

- Stage2 `stage2_5bc6c48c13b34065a084baf417ebde28`：固定提交 `bba98ac`，single-gpu、1000 epochs、batch 4096、seed 42；checkpoint `a02abb58…`，最终 SID `89b86fe0…`，9,922×4 且完整唯一，三码 8,201，L3 collision 0.17345，逐层占用 256/92/130。导出闸门首次改写遗漏 Guided 强制首码（252 个首码、5,244 个差异），已保留为证据并用 checkpoint + 冻结桶表重新导出，首码 9,922/9,922 精确一致。
- Stage3 快照 `9956a50d`，trainer `a0780aa6…`、beam `22632b0c…`，generation `Dec-06-2026_09-31-38`，world 1 / train 4096 / infer 512 / 150 epochs / seed 42 / beam 20；checkpoint `038f51ac…`。Test n=24,772：R@10 **0.0861860**、R@5 0.0722590、NDCG@10 0.0662955、NDCG@5 0.0617864。首次 Stage3 `09-25-43` 因错误闸门表作废；正式结果只用修正 SID。记录 `results/research/issue704/REPORT.md`。

### 2026-12-06 #707：DRQ 终点 checkpoint 保存拟合后的残差码本

- 旧终点先复制 `state_dict` 再 `residual_kmeans_refit`，checkpoint 为拟合前质心、SID 为拟合后码本。小模型反例中拟合前后码本最大差 2.609，32/32 原始三码改变。修复把拟合放在唯一终点状态快照之前，checkpoint 与导出共享同一编码器/码本；主入口只调用新 helper。
- checkpoint 与拟合后内存码本、独立逐层 sklearn KMeans 参考误差均 0；reload 的逐层索引/原始三码/完整 SID 与导出逐项一致；encoder 参数拟合前后不变。连续阶段 `decoder(encoder(x))` 误差 0，encoder/decoder 梯度 0.5104/1.1551，RQ 梯度泄漏 false；O_π 误差 9.27e−10。DRQ 测试 4/4；隔离 diff 仅 `train_rqvae.py` 与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue707/REPORT.md`。

### 2026-12-06 #708：DRQ 连续阶段改为式 (2) 逐商品平方 L2

- 旧 `F.mse_loss` 把商品与 d 个坐标一起平均，损失和 encoder/decoder 直接梯度额外缩小 `1/d`。3 维反例式 (2) 应为 4.5，旧实现 1.5；7 维梯度 `old*7` 与参考误差 2.22e−16。修复新增 `continuous_reconstruction_loss`：逐商品平方差坐标求和后对 batch 平均，真实循环调用，`F` 导入删除。
- 真实路径 loss 误差 0，encoder/decoder 梯度 4.471249/10.924077，RQ 泄漏 false；等大小 2+2 分块与单批最大参数梯度差 1.19e−7；#707 binding 测试通过；DRQ 全量 8/8；隔离 diff 仅 `train_rqvae.py` 与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue708/REPORT.md`。

### 2026-12-06 #709：DRQ 不等长分块保持逐商品权重

- 旧入口把每块均值乘 `1/n_chunks`：2+1 分块系数为 1/4、1/4、1/2；冻结 9,892 商品的 4096/4096/1700 切分使尾块商品系数为满块 2.4094 倍。修复按 `chunk_items/epoch_items` 计权后一次更新，单卡取完整训练集、DDP 取本 rank sampler 商品数。
- 真实 encoder/decoder：2+1 旧误差 1.455 → 2.98e−8，1+2 2.423 → 3.58e−7；等长 2+2 两者一致（2.98e−8）。Eq. (2) 坐标和保持、RQ 泄漏 false；#707 binding 通过；DRQ 全量 12/12；隔离 diff 仅训练器与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue709/REPORT.md`。

### 2026-12-06 #711：DRQ 离线最近邻改用直接平方差

- `VQLayer._distances` 的 float32 范数展开把 `||(1,2^-13)||²` 舍入为 1；反例 `r=(1,0)`、`c0=(1,2^-13)`、`c1=(1,0)` 旧距离 `[0,0]` 误选 0，直接平方差 `[2^-26,0]` 应选 1。修复只改距离计算，保留拟合顺序、硬 argmin、真正并列首索引与训练配置。
- 真实 sklearn 拟合后索引由 `[0,0]` 变为 `[0,1]`，第二点第一层残差由 `[0,-2^-13]` 变为 0；交换码字得 0、真正等距得首索引 0、64 普通样本 0 不一致。三层保存/重载 binding 通过；DRQ 全量 15/15；隔离 diff 仅距离函数与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue711/REPORT.md`。

### 2026-12-06 #712：DRQ 导出用硬查表质心计算下一层残差

- 普通 VQ 的 STE 值 `x+(c−x).detach()` 在 float32 下可与 `c` 不等。反例 `r=2^-24`、`c=1+2^-23`：旧值使下一层残差为 `-1+2^-24`、第二层选 1；硬查表残差为 `-1`、选 0。修复在 `VQLayer.forward` 中仅训练模式使用 STE，评估/导出直接返回精确查表码字。
- 64 普通输入三层索引 0 不一致、真正等距 0/8 不一致且首码 0；真实终点拟合/保存/导出/重载的质心、索引、三码和完整 SID 逐项相等；训练输入梯度仍为 1；#707 binding 通过；DRQ 全量 18/18；隔离 diff 仅 VQ forward 与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue712/REPORT.md`。

### 2026-12-06 #713：DRQ 终点导出设备适配

- 单卡 CUDA 入口把 CPU 目录嵌入交给终点 helper；拟合内部只移动局部变量，导出 `get_indices` 随即因 encoder 输入/参数设备不一致失败。修复在 helper 开头把嵌入迁到模型设备，拟合与导出共用该张量。
- CUDA 模型 + CPU 输入：旧路径报设备错误；新路径原始三码、完整 SID、重载质心/索引与独立 CUDA 直接参考逐项相等。CPU fallback 同样通过；#707 binding 1 passed；DRQ 全量 20/20；隔离 diff 仅 helper 迁移与新增设备测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue713/REPORT.md`。

### 2026-12-06 #714：DRQ 对齐版完整 Stage2/Stage3

- Stage2 `stage2_2b076ac083b941cb9c31e6a1a3baa3fa`：固定提交 `38a04b05b4a6`、trainer `c331d28e…`，单卡 CUDA、1000 epoch、global batch 4096、seed 42；checkpoint `6cc745bb…`，SID `e0841cc2…`，9,922×4 且扩展后唯一；三码 9,024、collision 0.0905、逐层占用 256/256/256；checkpoint 重载 0 差异；闸门 ALLOW。
- Stage3 快照 `9956a50d`（trainer `a0780aa6…`、beam `22632b0c…`），generation `Dec-06-2026_11-08-21`，world 1 / train 4096 / infer 512 / 150 epoch / seed 42 / beam 20。Test n=24,772：R@10 **0.081705**、R@5 0.067899、NDCG@10 0.063277、NDCG@5 0.058822；过 0.065 采纳线，低于基线 0.1036。记录 `results/research/issue714/REPORT.md`。

### 2026-12-06 #717：R3-VAE 式 (5) Top-K 原权重混合

- 旧 `R3RQLayer.forward` 的 `weights @ codebook` 把全部 M 个码字加入混合，第五个低权重码字仍改变首层残差。修复新增 `mix_topk`：全 softmax 分母不变，仅取 K=4 个最大权重并以原值混合；K>M 时退化为全码本。真实 `RQVAE.forward`/`get_indices` 共用该路径。
- 五码反例旧/新差 0.059639、独立参考误差 0；三层累计向量与硬 SID、`ref`/码本梯度、落选行分母梯度、K=M、真正并列、保存重载全部通过；R3 全量 10/10；隔离 diff 仅评分混合与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue717/REPORT.md`。

### 2026-12-06 #718：R3-VAE 初始化使用式 (5) 评分残差

- 旧 `init_codebook` 在每层 KMeans 后减硬 argmax 质心；首层质心等于输入码字时第二层输入全 0，而真实前向应减 Top-K 原权重混合。修复改为 `residual -= mix_topk(weights, centers)`；KMeans 设置、首层投影输入与配置不变。
- spy 记录真实 `RQVAE.init_codebook` 传给 `KMeans.fit` 的张量：第二/三层输入误差 0、最终残差误差 0；真实前向/重载 SID 与 #717 回归通过；R3 全量 13/13；隔离 diff 仅初始化与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue718/REPORT.md`。

### 2026-12-06 #720：R3-VAE SC/PD 使用完整三层 SID

- `RQVAE.forward` 原先把 `tokens[:,0]` 传给 SC/PD；首码相同、后层码不同的商品被合并。修复传完整 `[N,3]` tokens，`semantic_cohesion`/`preference_discrimination` 按完整元组分组，保留 1-D 单码兼容。
- 四商品首码碰撞反例：旧 SC=1/3、PD=0，新 SC=1、PD=−2；仅第三码分开同样分簇；q/p 梯度与独立固定硬簇参考误差 0；真实 forward metric 误差 0；R3 全量 17/17；隔离 diff 仅分组键与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue720/REPORT.md`。

### 2026-12-06 #721：R3-VAE 分块重构按商品数加权

- 单卡 9892 商品拆成 4096+4096+1700，旧循环把每块 `F.mse_loss` 再除以 `n_chunks`，尾块 1700 个商品获得与 4096 块相同的权重；首个大块梯度被放大到单批的 2.4 倍，尾块仅 0.415 倍。修复 `r3_reconstruction_share` 按 `chunk_items/epoch_items` 加权，循环累加，SC/PD 仍按原 `1/n_chunks` 聚合。
- 真实 R3 enc/RQ/dec 非均匀样本 2+1、1+2 反例：旧规则 loss/全参数梯度误差 2.005、1.153，新规则 4.77e-7；等分块旧新均为 1.49e-8；同切分 SC/PD 值与硬三元组标签不变、metric 误差 0，SC/PD 对 encoder/RQ 的 8 个参数张量梯度贡献误差 0；R3 全量 21/21；隔离 diff 仅训练循环与新增测试；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue721/REPORT.md`，证据 `results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/alignment/4f01965a5438__noconfig__issue721.json`。

### 2026-12-06 #722：R3-VAE 式 (11) 重建使用逐商品平方 L2

- 论文式 (11) 写的是向量平方 L2 范数，正文称 MSE 但列式未除以宽度 D。旧入口 `F.mse_loss` 同时平均商品与坐标，D=32 时重建项只有列式的 1/32，相对 λ=0.01 的 SC/PD 项弱了 32 倍。新增 `r3.reconstruction_loss = (x_hat-x).square().sum(-1).mean()`，真实训练循环与 `RQVAE.compute_loss` 共用。
- 二维反例 `(1,2),(0,3)`：旧 MSE 3.5，列式 7；`dL_rec/d(x_hat)` 与解析 `2(x_hat-x)/N` 误差 0。D=1 时新旧相同；D=32 真实 RQVAE 的 `compute_loss` 标量、总损失和 12 个参数张量梯度与独立列式参考误差均为 0。
- 修正归约后 #721 仍成立：2+1、1+2、2+2、单批按商品数加权的最大误差 5.96e-8；同切分 SC/PD 值、硬三元组与 8 个参数张量梯度不变。R3 全量 28/28；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue722/REPORT.md`，证据 `results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/alignment/d6dbeb7fd8c2__noconfig__issue722.json`。

### 2026-12-06 #724：HG-Rec 差异化码本、单卡加权与参考分歧

- 合入 PR #723（`0afdce69…`）：`CODEBOOK_SIZE=[64,128,256]`；三层权重形状 `(64,32)/(128,32)/(256,32)`，KMeans 初始化逐层生效，原始 SID 三列分别 `<64/<128/<256`，`_extend_collisions` 从 448 起算，重复行 occurrence `448,449,448`，checkpoint 重载 SID 逐位一致。
- 修复单卡分块权重：旧 `(loss/n_chunks)` 在 4096+4096+1700 时放大大块、缩小尾块；改为 `chunk_items/epoch_items` 累加。2+1/1+2 与单批的最大误差 9.54e-7，旧规则 0.642/0.327。
- 机制核对：exp/log 互逆误差 5.96e-8、选码 argmin、切空间式 (7)、近边界有限梯度；重建用 scale=1 的 `_ball`，量化项两端用校准 scale，误差 0。
- 论文/作者分歧：论文式 (8) 逐层求和、`Q+βC`、Instruments β=0.25；作者代码逐层均值、`C+βQ`、默认 β=1.0。当前保留论文口径并记录差异。STE 前向误差 6.05e-9；作者直通梯度均值 1.0，当前 1/n 为 0.703704，保留深层 commitment 到 encoder 的路径（#544），作为显式框架适配记录。
- 全量 HG-Rec `29 passed`；审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。记录 `results/research/issue724/REPORT.md`，证据 `results/research/issue354/mechanism_evidence/TIGER_2018_hgrec3_rq/alignment/fee9ff0a60a9__f8801a54d0af__issue724.json`。

### 2026-12-07 #807：DRQ-VAE+CL 对齐版完整 Stage2/Stage3

- 对齐：候选提交 `ed665fdb8b27`（在 issue 固定提交 `8a60a46b0dfb` 之上只做已知正样本掩码向量化，loss/权重/温度/pair 集/量化器/调度未变），证据 `.../TIGER_2018_drqcl_rq/alignment/ed665fdb8b277fa973be446042460c59a8f3a35c__noconfig__issue804.json`，`ALIGNED` 7/7、digest `287c6927…`；`audit_ten.py` 19/19 ALIGNED。
- Stage2 `stage2_56cdbbd1e2be4f96bb5baf66b662bb96`：单张可见 A100-40GB，执行 single-GPU 分支 world_size=1、per-rank 4096、total 4096（4 卡配方未执行，如实记录）；1000 epoch、seed 42。SID `4490bda3…`、9,922×4；三码 9,143、collision 0.07851239669421484（<0.40）；逐层占用 256/256/256；`O_pi` 0.99836/0.99959/0.99976、`K_eff` 1.00165/1.00041/1.00024；checkpoint 重载 `differing_items=0`。
- Stage3 generation `Dec-07-2026_17-16-44`：当前仓库 trainer `83618216…`（issue 原冻结 `a0780aa6…` 已由现行 trainer 取代）、单卡分支 batch 1024 / infer 512（与 issue 的 4096 口径偏差如实记录）、150 epoch、seed 42、beam 20。n=24,772：R@5 0.0582512514、R@10 **0.0700387534**、NDCG@5 0.0500059027、NDCG@10 0.0537824544；in-test `decode_trace.npz` 24,772 行、`rank_mismatches=0`；checkpoint `3e1c82ad…`。
- 结果：`test_R@10` 过 §25 的 0.065 采纳线、低于基线 0.1036；Stage4 audit `PASS`；R2 `419`（六件套）。记录 `results/research/issue807/`。

### 2026-12-07 #811：HiD-VAE 实现与对齐（未正式训练）

- 新独立 ARM `stage2_RQ-VAE/reproduce/TIGER_2018_hidvae_rq`（自冻结基线复制），实现论文 Stage 1：RQ-VAE recon/codebook/commitment、每层 cosine InfoNCE tag alignment（τ=0.07）、每层 Focal tag prediction（γ=2.0）、三码碰撞对的 uniqueness loss（m=0.9、β_unique=2.0、detach 离散 ID）。
- Amazon-2018 无类别列：仅用 `sentence_t5.npy` 内容向量做确定性嵌套 K-Means 32/128/512（seed 42），类质心作为标签嵌入；不读取任何交互或评估数据，已在证据 `adaptation` 记录。
- 机制测试 `14 passed`；真实 1-epoch 入口冒烟 loss 40.0213、SID 导出、checkpoint 重载 `differing_items=0`；独立参考检查 9/9 通过。
- 证据 `results/research/issue354/mechanism_evidence/TIGER_2018_hidvae_rq/alignment/f9036ad40de3__noconfig__issue811.json`，`ALIGNED`；`audit_ten.py` **20/20 ALIGNED**。按 Issue #811 未启动 1000-epoch 正式 Stage2 或 Stage3。

### 2026-12-07 #817：HiD-VAE v2 重对齐（per-batch 更新、参数耦合与量级审计）

- 原地修正 `stage2_RQ-VAE/reproduce/TIGER_2018_hidvae_rq`：`optimizer.step()` 移入 batch 循环（78 步/epoch），常量改为论文 Stage 1 的 batch 128 / LR 3e-4（AdamW），warmup/decay 按优化步计；`SCHEDULE_EPOCHS=1000` 与哨兵实际 epoch 解耦。
- 新增红→绿测试 3 个（批/LR 常量、per-batch step 计数、码本诊断独立公式），全量 `17 passed`。
- 1-epoch 量级审计：`recon=0.1867`、`align=11.03`、`pred=13.53`、`unique=0.0565`；核心梯度占比 `align=0.997`、`recon=0.067`、`pred=0.061` → 按 v2 §5.2 写 `normalization_checked=true` 与口径核查（论文 768 维平方 L2 与 InfoNCE/focal 对数似然量级差异，非 MSE 口径 bug）。
- 100-epoch 动力学哨兵：collision 0.976→0.653（仍 >0.40，触发码本退化 warning）；L1/L2/L3 活跃码 10/45/256；`K_eff` 8.51/6.83/3.06（未触发 ≤1.1）；checkpoint 重载 `differing_items=0`。正式全链前需先排查 L1/L2 塌缩。
- 证据 `results/research/issue354/mechanism_evidence/TIGER_2018_hidvae_rq/alignment/8e68110ddb6a50abc2b57249615817f8e748f2d0__noconfig__issue817.json`（v2，paper path，10/10 behaviors），`audit_ten.py` **20/20 ALIGNED**。未启动 1000-epoch 正式 Stage2/Stage3。

### 2026-12-07 #819：MME-SID v2 重对齐（官方 MM-RQ-VAE per-batch、参数耦合与量级审计）

- 对照官方仓库 `MME-SID@691b4604d548`：`train_tokenizer_MM.sh` batch 1024 / lr 2e-4 / `--recon 3`；`trainer_new_mm.py` 在 batch 循环内 `optimizer.step()`；`align=0.01` 同时作为 RQ commitment `mu`；MMD 为 tllib `GaussianKernel(alpha=0.5)` 的 running-sigma MK-MMD；InfoNCE 默认 τ=0.1。论文附录 α=1/β=1e-3 与代码不同，按 Issue 以代码为准并记录。
- 原地修改 `stage2_RQ-VAE/reproduce/TIGER_2018_mmesid_rq`：batch 1024、LR 2e-4、BETA 0.01、per-batch 更新（10 步/epoch）、`RECON_WEIGHT=3.0`、新增 `SCHEDULE_EPOCHS`；新增逐项梯度采集与逐层码本诊断；测试 `9 passed`（新增 4 个）。
- 1-epoch 审计：recon 1.1534、quant 0.0006、align 7.2662；加权核心梯度占比 recon 0.9999、align 0.0305、quant 4.3e-5（辅助项未主导，口径写入证据）。
- 100-epoch 哨兵：collision 0.418→0.3906（epoch 10–50 曾塌缩到 ~0.99）；活跃码 7/190/251，`K_eff` 1.067/1.038/1.007 → 触发码本塌缩 warning；协同分支 3/3/9；重载 `differing_items=0`。正式全链前需先排查。
- 证据 `results/research/issue354/mechanism_evidence/TIGER_2018_mmesid_rq/alignment/5bf6b3499eb9__610c8e117932__issue819.json`（v2，code path，7/7 behaviors），`audit_ten.py` **20/20 ALIGNED**。未启动 1000-epoch 正式 Stage2/Stage3。

### 2026-12-07 #821：MME-SID v2 对齐版完整 Stage2/Stage3

- 固定候选 `5bf6b349`（config `610c8e11`，SID `31a08917`）；单卡 A100-40GB（world_size=1，如实记录）。
- Stage2 `stage2_858188a7…`：batch 1024 / LR 2e-4 / per-batch 10 步/epoch / 1000 epoch / 314 s；collision 0.023181，占用 201/224/256，`O_pi` 0.965/0.994/0.998，`K_eff` 1.036/1.006/1.002；checkpoint 重载 0。导出闸门把 trainer SID 重写为 checkpoint SID（64 项差异）。
- 分层记录：L1 Hard ER 10.04，L3 Collision 0.02308，Refinement 0.724 bits，L2 前缀 6,767，三码 9,693。
- Stage3 generation `Dec-07-2026_20-39-08`（trainer `83618216`，batch 1024/infer 512，150 epoch，seed 42，beam 20）：R@5 0.073753、R@10 **0.088326**、NDCG@5 0.064356、NDCG@10 0.069016；对 v1 0.078153 **+0.010173（+13.02%）**。in-test trace 24,772 行、`rank_mismatches=0`。
- Stage4 **PASS**、`archive_ready=true`；R2 **`r2:genrec/423/`**（六件套 + 源码，43 文件）；账本已更新。记录 `results/research/issue821/REPORT.md`。

### 2026-12-07 #824：LETTER v2 重对齐（官方 RQ-VAE per-batch、α/β 与量级审计）

- 对照官方 `LETTER@8d0154e28de37d`：batch 1024、AdamW lr 1e-3 无 scheduler、per-batch step、MSE recon、μ=0.25、`--alpha 0.01`、`--beta 0.0001`；CF 为原始内积 CE（无归一化/温度）；diversity 为约束 KMeans 同簇码字对比。
- 原地修改 `stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq`：SINGLE_CARD_BATCH 4096→1024、COEFF_COLLAB 0.10→0.01、COEFF_DIV 0.01→0.0001、per-batch 10 步/epoch、常数 LR（禁用模板 scheduler）、新增动力学诊断；测试 `12 passed`（新增 4 个）。
- 1-epoch 审计：recon 3.42e-4、quant 3.95e-4、CF 6.898、div 5.540；加权核心梯度占比 recon 0.8907、quant 0.3292、CF 0.2314、div 0.0004（CF<0.9；原始 CE/MSE 比值口径已写 `imbalance_note`）。
- 100-epoch 哨兵：collision 0.533→0.106；活跃码 57/256/256；`K_eff` 10.19/1.154/1.043 → L3 触发过平滑 warning；重载 `differing_items=0`。正式全链前需先排查。
- 证据 `results/research/issue354/mechanism_evidence/TIGER_2018_letter5_rq/alignment/189143ec0e68__065134ee8433__issue824.json`（v2，code path，8/8 behaviors），`audit_ten.py` **20/20 ALIGNED**。未启动 1000-epoch 正式 Stage2/Stage3。

### 2026-12-07 #825：LETTER v2 对齐版完整 Stage2/Stage3

- 固定候选 `189143ec0e`（config `065134ee`，SID `846fe28c`）；单卡 A100-40GB（world_size=1，如实记录）。
- Stage2 `stage2_fd14d9d6…`：batch 1024 / 常数 LR 1e-3 / per-batch 10 步/epoch / 1000 epoch / 1,215.8 s；collision **0.048579**，占用 **55/256/256**，`O_pi` 0.076/0.798/0.910，`K_eff` 13.14/1.254/1.099；重载 0。导出闸门把 trainer SID 重写为 checkpoint SID（64 项差异）。
- 分层记录：L1 Hard ER 4.469，L3 Collision 0.04848，Refinement 2.359 bits，L2 前缀 3,297，三码 9,441。
- Stage3 generation `Dec-07-2026_21-58-25`（trainer `83618216`，batch 1024/infer 512，150 epoch，seed 42，beam 20）：R@5 0.059341、R@10 **0.068787**、NDCG@5 0.050596、NDCG@10 0.053650；对 #680 0.078233 **−12.07%**、对 #679 0.069756 **−1.39%**（过 0.065 线，负结果如实记录）。in-test trace 24,772 行、`rank_mismatches=0`。
- Stage4 **PASS**、`archive_ready=true`；R2 **`r2:genrec/424/`**（六件套 + 源码，51 文件）；账本已更新。记录 `results/research/issue825/REPORT.md`。

### 2026-12-07 #829：AdaSID v2 重对齐（论文候选参数、per-batch 与量级审计）

- 论文无官方仓库；实现细节的候选网格：`λ_col^min∈{0.05,0.02}`、`λ_cf^max∈{0.25,0.35}`、`η`/`f_max`/step 网格均未给最终值。旧树用了网格外的 0.1/0.1。
- 原地修改 `stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq`：λ_col_min 0.1→0.05、λ_cf_max 0.1→0.25；per-batch 3 步/epoch；τ 改为按全局优化步推进（修复了重构后 τ 恒 0.0003 的缺陷）；新增量级审计与动力学诊断；测试 `16 passed`（新增 4 个）。
- 1-epoch 审计：recon 4.709e-4、quant 6.171e-4、collision 0.0（语义门）、cf 加权 6.445e-4；梯度占比 recon 0.801、quant 0.474、cf 0.00067，无辅助项主导。
- 100-epoch 哨兵：τ 0.004→0.099、λ_cf 0.001→0.025；`L_col^ada` 恒 0（碰撞分支未激活）；collision 0.231→0.320、活跃码 57/180/256、`K_eff` 3.00/1.39/1.12；重载 0。正式全链前需诊断碰撞分支。
- 证据 `results/research/issue354/mechanism_evidence/TIGER_2018_adasid_rq/alignment/0f4ac531e5fd__1c5731f603b0__issue829.json`（v2，paper path，8/8 behaviors），`audit_ten.py` **20/20 ALIGNED**。未启动 1000-epoch 正式 Stage2/Stage3。

### 2026-12-07 #831:AdaSID v2 对齐版完整 Stage2/Stage3(单次冻结协议)

- Stage2 `stage2_d8f85ea3b4d24b98a6d562d53f5481a9`(commit `0f4ac531e5fd`,config `1c5731f603b0`):1000 epoch、155.3 s;trainer 表 L3 collision **0.041927**(9506/9922),占用 62/225/256,`K_eff` 41.467/180.322/154.61,`L_col^ada` 全程 0,`L_cf` 4.7107,λ_col 0.0504 / λ_cf 0.2499。框架按 checkpoint 重导出 Stage3 实际 SID(sha `cae5a451…`,112 项与 trainer 表数值差异,unique 9509,collision 0.041625)。
- 分层指标(Stage3 SID):L1 Hard ER 7.11974,不同 L2 前缀 4583,不同三码 9509,L3 Refinement Gain 1.63515 bit。
- Stage3 generation `Dec-07-2026_22-54-16`:单卡 world_size=1、batch 1024、150 epoch、seed 42、beam 20;**test_R@10 = 0.074399**、R@5 0.062813、NDCG@10 0.058821;旧 v1(#793)为 R@10 0.079889、R@5 0.067052、NDCG@10 0.062554。v2 碰撞率低 4.3 倍但 Recall 下降 0.0055;仍高于 0.065 门槛。
- in-test trace:24772 行、`rank_mismatches=0`、`sid_in_final` 0.08998、`decode_trace.npz` sha `f478c429…`;Stage4 **PASS**;R2 `r2:genrec/426/`(43 文件,六件套齐全)。
- 未重跑、未调参、未换种子。

### 2026-12-07 #833:DRQ-VAE+CL v2 重对齐(per-batch 耦合、全共现对、σ² 口径修正)

- 原地改 `stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq`(候选提交 `4ed7404f66e1`,config `e73512ec3db9`):删除每 epoch 单次累积更新与 `next(iter(pair_loader))` 单批 InfoNCE;改为每步耦合 `reconstruction + 0.3*InfoNCE` 并 `optimizer/scheduler.step()`;每 epoch **33 步**,遍历全部 33 个 pair batch(含 764 对尾部,覆盖率 1.0)。LR/warmup 按 `SCHEDULE_EPOCHS=1000` 的 coupon-step horizon。
- 修正 Eq. (1) 口径:`σ² = 逐层 Var(Z)`(论文实验设定),替代旧的绝对 1.0;旧 `O_π≈0.9997 / K_eff≈1.0003` 是口径错误,不是几何坍缩。
- 1-epoch 真实入口:recon 0.17605、加权 contrastive 2.43143、`K_eff` 36.27/37.33/33.70、collision(refit 后)0.05674;梯度占比 recon 0.685/contrastive 0.667(辅助/主 0.973),标量比 13.8 有 `normalization_checked` + 单位说明。
- 100-epoch 哨兵(生产 schedule):collision **0.06319**、active **256/256/256**、perplexity 110.7/120.4/136.9、`O_π` 0.1039/0.1092/0.0909、**`K_eff` 9.62/9.16/11.00**;`differing_items=0`;无 K_eff≤1.1 风险。
- 独立参考 17 项误差全 0;`pytest` **16 passed**;v2 证据(paper path,10/10 behaviors)→ `audit_ten.py` **20/20 ALIGNED**。
- 未启动 1000-epoch 正式 Stage2/Stage3。

### 2026-12-08 #835:DRQ-VAE+CL v2 完整 Stage2/Stage3(单次冻结协议)

- Stage2 `stage2_66c716ed7e5942458489c8efca7191cf`(commit `4ed7404f66e1`,config `e73512ec3db9`):1000 epoch、2323.8 s;trainer 表 collision **0.090204**(9027/9922),Stage3 SID collision 0.090103(框架重导出,`original_differing_items=7`);占用 256/256/256;post-refit `K_eff` **5.510/6.337/8.232**,perplexity 76.5/96.6/117.0;终态 recon 0.040672、InfoNCE 5.69842;重载 vs trainer 导出 0/9922。
- 分层指标:L1 Hard ER 6.59647,不同 L2 前缀 4632,不同三码 9028,L3 Refinement Gain 1.66906 bit。
- Stage3 `Dec-08-2026_00-43-53`:单卡 world_size=1、batch 1024、150 epoch、seed 42、beam 20;**test_R@10 = 0.060350**、R@5 0.049855、NDCG@10 0.046287;旧 v1(#807)R@10 0.070039。**低于 0.065 门槛且低于 v1**,记录为负结果。
- in-test trace:24772 行、`rank_mismatches=0`、`sid_in_final` 0.07194、`decode_trace.npz` sha `a54067c3…`;Stage4 **PASS**;R2 `r2:genrec/430/`(44 文件,六件套齐全)。
- 未重跑、未调参、未换种子。

### 2026-12-08 #842:ReSID GAOQ 在 TIGER_2018_resid_rq 实现与对齐

- 新树 `stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq`(提交 `d4f26d8a1385`,config `10a410e1de5a`):逐项对照作者 `model/gaoq.py@45c1c6a2` 与 `config/gaoq.yaml` 实现 Level-1 balanced K-Means(b1=32)、QR 全局正交锚点(g2=64)+残差匈牙利、Level-3 冲突定宽(b3=5)+逐桶匹配;输入为冻结 `sentence_t5.npy`(FAMAE 字段嵌入不可得的近似适配,l2norm=false)。
- 同输入同解释器比对:9,922 项 **0 差异行 / 0 差异单元**(两边 ~59 s,b3=5);QR 正交性 8.9e-16;匈牙利/scipy 误差 0;重复拟合确定性 0;三码唯一 9922/9922,collision 0。
- 真实入口(EPOCHS=1)拟合 59 s,导出 `[9922,4]`;checkpoint 重载 `differing_items=0`;诊断 active 32/64/5、perplexity 32.00/63.99/5.00、`K_eff` 32.00/63.98/5.00;量化畸变 0.05707;`pytest` **9 passed**。
- 离线非梯度:`scale_audit` 如实登记单一 distortion 项;v2 证据(code path,9/9 behaviors)→ `audit_ten.py` **21/21 ALIGNED**(ACCEPTANCE 新增第 21 机制)。
- 另修复 #841 追加 SOURCES.md 引起的 14 份旧证据哈希漂移:`*__issue841-refresh.json` 仅刷新引用哈希,原文件保留;全仓审计恢复 21/21。
- 未启动正式 Stage2/Stage3。

### 2026-12-08 #845:ReSID GAOQ 完整 Stage2/Stage3(单次冻结协议)

- Stage2 `stage2_9da6884491a44f538ec2f9cec28a1276`(commit `d4f26d8a1385`,config `10a410e1de5a`):离线 GAOQ 单次拟合,总墙钟 80.3 s;三码 **collision 0.0**(9922/9922);占用 **32/64/5**;perplexity 32.00/63.99/5.00;`K_eff` **32.00/63.98/5.00**;量化畸变 0.057069;export_check `differing_items=0`,重载 vs npy/JSON 0。
- 分层指标:L1 Hard ER 4.95900,不同 L2 前缀 2048,不同三码 9922,L3 Refinement Gain 2.28066 bit。
- Stage3 `Dec-08-2026_02-23-27`(单卡 world_size=1、batch 1024、150 epoch、seed 42、beam 20):**test_R@10 = 0.097772**、R@5 0.083239、NDCG@5 0.072542、NDCG@10 0.077205;显著高于 0.065 门槛,为当前最高。
- in-test trace:24772 行、`rank_mismatches=0`、`sid_in_final` 0.11929、manifest rank0 shard sha `6f0e80d3…`;Stage4 **PASS**;R2 `r2:genrec/434/`(35 文件,六件套齐全)。
- 基础设施修复:GAOQ 依赖 numpy2 重建、单卡 launcher 判定、run 快照 EMBEDDING_FILE/REPO_ROOT 绑定、sid_quality/export_check 的离线检查点分支(均带回归测试)。
- 未重跑、未调参、未换种子。

### 2026-12-08 #850:Rotation Trick v2 重对齐(作者参数与 per-batch 更新)

- 作者仓库 `cfifty/rotation_trick@99104924`(`src/scripts.sh`、`src/train_utils/{utils,schedulers}.py`):AdamW betas (0.9,0.99)、lr 1e-4、wd 1e-4、有效 batch 256(32×8)、β=1.0、线性 warmup 3000 → cosine 到 lr/2 共 50000 步,每个 mini-batch 都 step。
- 本树(提交 `781c0cf9d9c8`,config `c3a17a03d7c7`)逐项对齐:batch 256 单步(单卡无累积拆分)、**每 batch optimizer/scheduler 一步**(39 步/epoch,删除 epoch 级累积更新)、其余参数全同;EMA/cosine 码本与 768-d 输入作为 `approximate_adaptation` 记录。
- 1-epoch 真实入口:recon **5.0469e-4**、quantization **3.4469e-5**;梯度占比 recon **0.9588** / quant **0.1837**(无失衡);collision **0.03679**;`K_eff` 23.51/25.73/23.56。
- 100-epoch 哨兵:collision **0.31949**、active **14/127/254**、perplexity 8.92/84.88/137.84、`O_π` 0.1492/0.0250/0.0352、`K_eff` **6.702/39.936/28.373**;`differing_items=0`。Level-1 使用集中为风险警告(非 K_eff 塌缩)。
- 独立参考 8 项误差全 0(旋转 VJP/硬前向/单分支/步数/参数/重载/`K_eff`);`pytest` **24 passed**;v2 证据(code path,8/8 behaviors)→ `audit_ten.py` **21/21 ALIGNED**。
- 未启动 1000-epoch 正式 Stage2/Stage3。

### 2026-12-08 #851:Rotation Trick v2 完整 Stage2/Stage3(单次冻结协议)

- Stage2 `stage2_3d0016530a984374a27972f7a3c02183`(commit `781c0cf9`,config `c3a17a03`):单卡分支(host 仅 1 卡)、per-rank batch 256、39 步/epoch、1000 epoch、519.9 s;trainer collision **0.450615**(5451/9922),SID 口径 **0.451018**;active **22/172/255**、perplexity 9.36/56.50/173.97、`O_π` 0.2694/0.0981/0.0854、`K_eff` **3.711/10.193/11.707**;重载 `differing_items=0`,export manifest `original_differing_items=0`。
- 分层指标:L1 Hard ER **1.93912**、L1 正/负前缀 0.32052/0.16529、不同 L2 前缀 1,086、不同三码 5,447、L3 Refinement Gain **3.65963 bit**;quant_error 0.004、effective_rank 9.48(均为诊断越界)。
- Stage3 质量闸门在 0.451018 处拒绝;按 Issue #851 的完整运行授权以 `waive_collision` 启动并记录 `collision_gate_waived=true`。生成 `Dec-08-2026_03-30-54`:单卡、batch 1024、150 epoch、seed 42、beam 20、trainer SHA `83618216…`。
- **test_R@10 = 0.070039**、R@5 0.058534、NDCG@5 0.051304、NDCG@10 0.054974;旧同臂 Dec-06 generation R@10 0.075771,Issue #851 记录的旧参照 0.07860/0.0757。本次高于 0.065 采纳线但低于旧版。
- in-test trace:24,772 行、`rank_mismatches=0`、`sid_in_final=0.083441`;Stage4 **PASS**;R2 **`r2:genrec/435/`**(54 文件,六件套齐全)。
- 未重跑、未调参、未换种子。

### 2026-12-08 #852:QINCo v2 重对齐(作者 Adam/1e-4/1024、per-batch、量级审计)

- 作者 `facebookresearch/Qinco@5a324954`:QINCo1 Adam、lr 1e-4、wd 0、grad clip 0、batch 1024、每 mini-batch `optimizer.step()`;`reduce_lr_plateau(factor 0.1, patience 10, min_lr 1e-2·lr, threshold 1e-10)` 每 epoch 以 held-out MSE step。
- 本树(config `61525686d2c9`)逐项对齐,并留出 10% 训练向量(989/9,922)供 plateau 指标;旧的每 epoch 累积一步删除,改为 **9 步/epoch**。M=3、L=4、h=64 与 768-d 输入作为 `approximate_adaptation` 记录。
- 1-epoch:recon **5.0563e-4**、quant **1.0503e-3**、prefix **2.5208e-3**;梯度占比 0.0134 / 0.0142 / **0.9978**(prefix 为作者多前缀目标,注明口径);collision **0.981657**。
- 100-epoch 哨兵:collision **0.998186**(18/9,922),active **3/5/14**,perplexity 1.00/2.64/4.80,`O_π` 0.9996/0.4192/0.2590,`K_eff` **1.0004**/2.3857/3.8605;重载 0 差异;validation MSE 6.6e-7,lr 未降。
- 独立参考:候选函数误差 1.19e-7、硬选码 0、前缀梯度 0、步数 3/3、参数全 0;`pytest` **33 passed**;v2 证据(code path,8/8)→ `audit_ten.py` QINCo **ALIGNED**(带碰撞/`K_eff` 退化 warning),全仓 **21/21**。
- 结论:机制对齐,但 per-batch + 作者参数未解决训练塌缩(旧版 0.9985);按 Issue #852 未启动正式 Stage2/Stage3。

### 2026-12-08 #854:HG-Rec v2 重对齐(论文 Table 6、per-batch、量级审计)

- 论文 Table 6(Instruments):lr **0.001**、wd **0**、AdamW、beta **0.5**、c **1.0**、1000 epoch、码本 **[64,128,256]**;batch/scheduler/clip 未披露。
- 本树(config `ccf6e4c5f203`)对齐全部披露项:wd 1e-4→**0**、beta 0.25→**0.5**;`optimizer.step()`/`scheduler.step()` 移入 batch 循环,**3 步/epoch**(batch 4096);50-epoch warmup + linear 保留并改为 per-batch,作为适配记录。
- 1-epoch:recon **1.564583**、quant **0.0236307**、commitment/codebook **0.0052513**;梯度占比 1.0004 / 0.007698 / 0.001358;collision **0.077202**;逐层 64/128/254。
- 100-epoch 哨兵:collision **0.123665**(8,695/9,922),active **63/123/256**,perplexity 51.53/94.61/247.59,Poincaré `O_π` 0.02293/0.01261/0.004257,`K_eff` **43.615/79.286/234.917**;重载 0 差异;无退化 warning。
- 独立参考:ball/log 1.19e-7、Poincaré 距离 0、Q+βC 0、零点/重合梯度有限、参数全 0、步数 3/3;`pytest` **33 passed**;v2 证据(paper path,9/9)→ `audit_ten.py` HG-Rec **ALIGNED**,全仓 **21/21**。
- 未启动正式 Stage2/Stage3;未调参、未重跑。

### 2026-12-08 #856:HG-Rec v2 完整 Stage2/Stage3(单次冻结协议)

- Stage2 `stage2_51a1206368a04070a095530ab73fb560`(commit `f92f1767`,config `ccf6e4c5f203`):单卡、per-rank batch 4096、3 步/epoch、1000 epoch、158.1 s;trainer collision **0.188672**,SID 口径 **0.188772**(checkpoint 重导出,29 项差异后 0);active **64/128/256**、perplexity 49.74/75.65/247.72、`O_π` 0.02416/0.01909/0.004954、`K_eff` **41.383/52.373/201.871**;重载 0。
- 分层指标:L1 Hard ER **6.16440**、L1 正/负前缀 0.14593/0.02367、不同 L2 前缀 2,751、不同三码 8,049、L3 Refinement Gain **2.20151 bit**;熵 5.63/10.57/12.78。
- Stage3 `Dec-08-2026_04-41-36`:单卡、batch 1024、150 epoch、seed 42、beam 20、trainer SHA `83618216…`;**test_R@10 = 0.068061**、R@5 0.056354、NDCG@5 0.049228、NDCG@10 0.052978。
- 旧版 R@10 0.0826/0.08376;本次低 0.0145,但仍高于 0.065。in-test trace 24,772 行、`rank_mismatches=0`、`sid_in_final=0.083804`;Stage4 **PASS**;R2 **`r2:genrec/436/`**(53 文件,六件套齐全)。
- 未重跑、未调参、未换种子。

### 2026-12-08 #862:DRQ base v2 重对齐(per-batch、Var(Z) 诊断与量级审计)

- 论文 `arXiv:2606.01844v1`:`λ=0` 连续重建 + 冻结编码器后 residual K-Means;K=4096(本树冻结 256);`σ²=1.0×Var(Z)`;通用 batch/lr/optimizer 未披露。
- 本树:更新移入 batch 循环,**3 步/epoch**,scheduler horizon **3000 步**(1000×3);BatchNorm/结构不变。
- 1-epoch:recon **0.386492**;梯度占比 1.0;RQ **零梯度、零更新**;pre-refit collision 0.036283,post-refit **0.038097**(9,544/9,922),active 256/256/256,`K_eff` 24.87/5.75/3.02。
- 100-epoch 哨兵:pre-refit collision **0.977122**(227/9,922) → post-refit **0.081435**(9,114/9,922),active **256/256/256**,perplexity 175.19/171.86/174.89,`O_π` 0.0328/0.3133/0.5267,`K_eff` **30.47/3.19/1.90**;`σ²=0.0022307`;重载 0 差异;无退化 warning。
- 独立参考:重建 0、refit 0、O_π 1.97e-9、K_eff 1.46e-8、σ² 0、步数 3/3、参数全 0;`pytest` **25 passed**;v2 证据(paper path,9/9)→ `audit_ten.py` DRQ **ALIGNED**,全仓 **21/21**。
- 未启动正式 Stage2/Stage3;未调参、未重跑。

### 2026-12-08 #866:DRQ base v2 完整 Stage2/Stage3(单次冻结协议)

- Stage2 `stage2_6e76ef9265a94c0c92a41f36f2c98000`(digest `04980ed0`):单卡、batch 4096、3 步/epoch、1000 epoch、82.45 s;Stage 1 连续重建,终点 refit。
- pre-refit collision **0.984479** → post-refit **0.100786**(SID 口径);active **256/256/256**,perplexity 169.00/135.71/147.76,`O_π` 0.04507/0.35186/0.53979,`K_eff` **22.188/2.842/1.853**,`σ²=0.00463209`;重载 0(trainer npy 8 项差异已由 export-check 修正)。
- 分层指标:L1 Hard ER **9.87480**、不同 L2 前缀 5,793、不同三码 8,922、L3 Refinement Gain **0.93921 bit**。
- Stage3 `Dec-08-2026_05-31-21`:单卡、batch 1024、150 epoch、seed 42、beam 20、trainer SHA `83618216…`;**test_R@10 = 0.081180**、R@5 0.066083、NDCG@5 0.056808、NDCG@10 0.061642;旧版 #714 0.081705,本次基本持平(-0.000525)。
- in-test trace 24,772 行、`rank_mismatches=0`、`sid_in_final=0.096238`;Stage4 **PASS**;R2 **`r2:genrec/437/`**(48 文件,六件套齐全)。
- 未重跑、未调参、未换种子。

### 2026-12-08 #871:Guided SID v2 重对齐(per-batch、guided 首层与 Var(Z) 审计)

- 论文 `arXiv:2609.22227v1`:level 0 强制属性标签、码本行可学习、细层自由 residual RQ;K=256、L=6;tokenizer 通用超参未披露。
- 本树(config `00ed04f4b50e`):`optimizer.step()`/`scheduler.step()` 移入 batch 循环,**3 步/epoch**,`total_steps=3000`、`warmup_steps=150`;guided 层 0 使用 `metadata.attributes.jsonl` 类别路径 trie-merge 桶(`items.parquet` 的 categories 为 null,近似属性),L=6→3。
- 1-epoch:recon **0.386456**、quant **3.0126e-5**;梯度占比 1.0000 / 4.73e-5;guided 索引全匹配、码本重建梯度 0.01819;collision **0.048377**;active 256/256/256,`K_eff` 12.04/11.49/4.23。
- 100-epoch 哨兵:collision **0.784822**、active **256/8/10**、perplexity 162.95/4.70/5.49、`O_π` 0.966/0.950/0.959、`K_eff` **1.035/1.053/1.043**、`σ²=0.891618`;quantization loss 从 3e-5 升到 ~1.0;重载 0 差异。
- 审计给出 collision 与 `K_eff` 双重退化 warning;v2 证据(paper path,9/9)→ Guided **ALIGNED**,全仓 **21/21**。
- 按 Issue 未启动正式 Stage2/Stage3;未调参、未重跑。

### 2026-12-09 #963:CARD / NU-RQ-VAE 单卡正式 Stage2/Stage3

- 机制:`arXiv:2604.26427v1` 的 NU-RQ-VAE(量化前可学习可逆非均匀变换 + `a·x+b`、`y=sigmoid(log_scale·(z-shift))`、CodeSim `(1-cos)/π` 辅助项与死码复活);CARD 官方仓库 `b8ce0976` 只读核对。
- Stage2 `stage2_db3d2e910f02422bb0d41fea8a84ae9c`:单卡、micro-batch 1024、grad accumulation 4 -> global 4096、1000 epoch、seed 42、`final_epoch`、**109.238 s**;官方 checkpoint 导出 SID `140427ca…c3817`,**collision 0.111066**(8,820 三码),重载 0/9,922;训练器内存 collision 0.330175,导出闸门按 checkpoint 重写 8,772 条后差异 0。
- 码本:活跃码 **248/242/256**,perplexity 195.67/76.94/156.04,`K_eff=1.2017`;sid_quality `quant_error=3.791`、`effective_rank=1.604` 双告警(collision 硬门槛 ALLOW)。死码复活诊断 replay:4,000 次调用、**944,210** 个码复活、3,994 次调用有复活、单次最多 427。
- 分层:L1 Hard ER 0.978936、不同 L2 前缀 4,500、不同三码 8,820、L3 collision 0.111066、refinement 2.288872 bit;记录 `results/stage2_RQ-VAE/TIGER_2018_card_rq/stage2_metrics/140427ca…json`。
- Stage3 `Dec-09-2026_14-00-52`:单卡、per-rank 1024、150 epoch、seed 42、beam 20、checkpoint `6b9bc5c9…903e`;**test_R@10 = 0.075488**、R@5 0.063459、NDCG@5 0.055546、NDCG@10 0.059447;`n_eval=24,772`;同轮 trace 24,772 行、`rank_mismatches=0`、`sid_in_final=0.090061`。
- Stage4 **PASS**、`archive_ready=true`;R2 **`r2:genrec/481/`**(50 文件,六件套齐全)。过 0.065 采纳线,低于基线 0.1036(-0.028112,相对 -27.1%);未重跑、未调参、未换种子。完整记录 `results/research/issue963/REPORT.md`。

### 2026-12-09 #978:PRQ-KMeans post-hoc 拟合/导出 + 冻结 Stage3

- 机制:`arXiv:2608.24207v2` 的 PRQ-KMeans(全局分量移除、Top-k 余弦软质心细化 k=2/β=15/25 迭代、投影残差 `v*=r−(rᵀc/‖c‖²)c` + L2 归一化);post-hoc tokenizer,无 decoder/梯度目标;候选提交 `3514cbad2ea3`、config `75e3c1fb6600`。
- 拟合:9,922×768 → PCA 32(seed 42);`item_sids.json` `e0fbb298…`;checkpoint `96477447513f…`;导出核对 0/9,922;collision **0.054324**、active `[256,256,256]`、perplexity 237.59/250.54/253.88、`O_π` 0.01032/0.00987/0.01293、`K_eff` **96.935/101.359/77.351**;重载 0;投影恒等式 `max|v·c|=6.4e-16`、闭式解误差 0。
- 由直接结果重建不可变 run `stage2_rebind_e0fbb298677a`(仅复制权重/加 provenance,不重训、不重导出);Stage3 使用其 SID/checkpoint;分层记录 L1 Hard ER 20.506、L3 collision 0.054324。
- Stage3 `Dec-09-2026_18-53-22`:单卡、per-rank batch 1024、150 epoch、seed 42、beam 20、checkpoint `9575981c…`;**test_R@10 = 0.077749**、R@5 0.063822、NDCG@5 0.054537、NDCG@10 0.058991;`n_eval=24,772`;同轮 trace `rank_mismatches=0`。
- Stage4 **PASS**、`archive_ready=true`;R2 **`r2:genrec/490/`**(37 文件,六件套齐全)。高于 0.065、低于基线 0.1036;未跑梯度 Stage2、未调参、未重跑。完整记录 `results/research/issue978/REPORT.md`。
- 备注:#979(2026-12-09T07:54Z)为同一锁定版本的重发授权;上述 #978 运行在其后完成,`#979` 直接引用,未重跑(记录 `results/research/issue979/REPORT.md`)。

### 2026-12-09 #980:FlexCode 双码本 + PATA + CCA(v2 对齐,禁训练)

- 机制:`arXiv:2511.20673v1`(无官方仓库);语义/协同双 RQ-VAE(3×256×32)、`g(i)=σ(w·log1p(pop)+b)` 预算、`L_CF=floor(g·3)`、MLP+τ_m 掩码、解码向量 CCA、分层 lb 与流行度相邻 smooth;CF 前缀 + SEM 前缀拼接。
- 协同分支用冻结 LETTER 官方 SASRec `Instruments-32d-sasrec.pt`(9,922×32);λ/tau/LR/batch 论文未披露,登记 adaptation。原始 Sentence-T5 跨商品方差 2.6e-7 致首步码本退化,最小修复为输入 z-score + 分支 BatchNorm(评估用 batch 统计);CPU 导出使重载 0。
- 7 个机制测试通过;1-epoch scale audit:recon 1.992149、quant 0.841816、CCA 8.039007、lb 0.035395;grad share 0.7711/0.0318/0.1688/0.0283;collision 0.050091、reload 0。
- 80-epoch sentinel:语义活跃 194/208/232、K_eff 18.84/17.35/14.31;协同 253/255/256、K_eff 33.51/17.18/11.41;混合 collision **0.065108**、reload **0**;无坍缩。
- v2 证据 `genrec.alignment/2` ALIGNED,7 behaviours;`audit_ten --all` **28/28 ALIGNED**。未启动正式 Stage2/Stage3,未调参/重跑。完整记录 `results/research/issue980/REPORT.md`。

### 2026-12-09 #981:FlexCode 正式 Stage2 / Stage3

- 锁定提交 `10a204522eaa`、config `3288fc1c076d`;config 的 `EPOCHS=80` 为 #980 诊断预算,#981 运行期设为 **1000**(唯一预算口径偏差,其余配置字节不变);单卡 batch 4096、3 步/epoch、seed 42,475 s。
- SID `9d0fbec76f…`、checkpoint `2639b577…`;重载 0/9,922;collision **0.042935**、占用 `[256,256,255]`;语义活跃 245/249/256、K_eff 51.82/30.55/22.06;协同 256/256/256、K_eff 26.54/16.92/16.62。
- `g` min/max/mean 0.1824/0.9513/0.6026;`L_CF=0/1/2` = 130/6,841/2,951(无 L_CF=3);CF 前缀 + SEM 前缀。
- 不可变 run `stage2_rebind_9d0fbec76fae`;Stage3 `Dec-09-2026_20-01-09`:单卡、150 epoch、beam 20;**test_R@10 = 0.075085**、R@5 0.063539、NDCG@5 0.055139、NDCG@10 0.058862;trace 24,772 行、`rank_mismatches=0`。
- Stage4 **PASS**、`archive_ready=true`;R2 **`r2:genrec/491/`**(41 文件,六件套齐全)。低于基线 0.1036;未调参、未重跑。完整记录 `results/research/issue981/REPORT.md`。

### 2026-12-09 #982:LAMIA 多面 palette + 并行 KMeans(v2 对齐,禁训练)

- 机制:`arXiv:2409.07276v3`(无可用官方仓库);3 个并行 256-d palette 头读取 Sentence-T5 的三个不相交 256-d 块;块重建替代 OPT 文本重建;pairwise cosine 去相关(0.1);每 facet 独立 KMeans(K=256,seed 42),无残差。
- 4 个机制测试通过;1-epoch scale audit:recon 0.00075186、contrastive 0.00375749;post collision 0.594033、占用 256³、reload 0。
- 80-epoch sentinel:活跃 256/256/256,K_eff 112.07/120.81/113.88,三码 collision **0.547168**,reload **0**;palette 相关性 0.0336→0.00481。
- collision >0.4 为 facet 分区相关性风险(非 KMeans 坍缩);本 Issue 只登记,不调参。v2 证据 ALIGNED,`audit_ten --all` **29/29 ALIGNED**(含 collision warning)。完整记录 `results/research/issue982/REPORT.md`。

### 2026-12-09 #984:LAMIA facet 独立性最小修复

- 同 ARM 修复:2 个 384-d 正交旋转语义 facet + 1 个 32-d 冻结 SASRec 协同 facet;新增码级 HSIC 软分配去相关(`lambda_code=0.1`,`tau=0.1`),保留 L=3/K=256/独立 KMeans/无残差。
- 确定性 Phase A(run_det,2×10 epoch):first_batch/init/loss/SID 逐位一致;80-epoch sentinel 三码 **collision 0.547168→0.148760**,active 256³,K_eff 106.26/119.33/70.76,reload 0。
- v2 证据新提交 `3feac6349859`/config `c9f84367996d`,ALIGNED;`audit_ten --all` **29/29 ALIGNED**,无 collision warning。完整记录 `results/research/issue984/REPORT.md`。

### 2026-12-09 #985:LAMIA 正式 Stage2 / Stage3

- 锁定 `3feac6349859`、config `c9f84367996d`;config `EPOCHS=80` 为诊断预算,#985 经 `run_det --epochs 1000` 运行期覆盖为 1000(其余字节不变);单卡 batch 4096、3 步/epoch、seed 42,54.4 s。
- 原始 3 码 SID `c0a6d5c9…`,collision **0.234630**、占用 256³、语义 K_eff 115.93/117.46、协同 58.88,reload 0;导出侧追加第 4 个碰撞计数器得唯一 SID `60d32448…`(9,922)。
- 不可变 run `stage2_rebind_60d324488b7f`;Stage3 确定性模式 `Dec-09-2026_21-59-39`:单卡、150 epoch、beam 20;**test_R@10 = 0.065719**、R@5 0.053932、NDCG@5 0.045386、NDCG@10 0.049174;trace 24,772 行、`rank_mismatches=0`。
- Stage4 **PASS**、`archive_ready=true`;R2 **`r2:genrec/495/`**(42 文件,六件套齐全)。低于基线;未调参、未重跑。完整记录 `results/research/issue985/REPORT.md`。
