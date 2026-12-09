# Issue #980 FlexCode 实现与 v2 对齐报告

日期:2026-12-09。ARM `stage2_RQ-VAE/reproduce/TIGER_2018_flexcode_rq`;候选提交 `10a204522eaa`;config `3288fc1c076d…`。本 Issue **只做实现与对齐**,未启动正式 1000-epoch Stage2 或 Stage3。

## 1. 机制实现

- 双 RQ-VAE:语义分支(`Sentence-T5` 768-d)+ 协同分支(冻结 `reprodce_data/code/LETTER/RQ-VAE/ckpt/Instruments-32d-sasrec.pt`,9,922×32,SHA-256 `2197f883…`);各 3×256×32,重建 + VQ 损失。
- 预算:`g(i)=σ(w·log1p(pop(i))+b)`,`L_CF=⌊g·3⌋`,`L_SEM=3−L_CF`;`pop` 为训练集交互频次。
- MoE:浅层 MLP(输入 `log1p(pop)`)→ 2 logits → 温度 softmax → `α=π_col`;`τ_m=0.1` 的 sigmoid 掩码 `m_k`;推理用 `floor(g·L)` 离散化。组合 token 顺序为 **CF 前缀 + SEM 前缀**(`[z_CF, z_SEM]`)。
- CCA:在**解码后的重建向量**上做对称 InfoNCE(投影头、余弦、`τ=0.1`),正例同商品、负例 batch 内其它商品。
- 正则:分层(流行度四分位)负载均衡 `L_lb`;按流行度排序的相邻 α 平滑 `L_smooth`。总目标 `L_SCL+L_CCL+0.1L_CCA+0.01L_lb+0.01L_smooth`(λ 为论文未披露项的 adaptation 假设)。
- 每 mini-batch `optimizer.step()`/`scheduler.step()`;batch 4096、3 步/epoch(9,922/4,096),AdamW、50 步 warmup + linear 到 0.2。

### 适配与最小修复(如实记录)

- 无官方 FlexCode 仓库;论文未披露 λ、τ、LR、batch 等,已登记 `approximate_adaptation` 与 `information_loss`。
- 协同嵌入使用冻结的 LETTER 官方 SASRec 矩阵(同 Instruments 9,922 商品),不在本 Issue 重训 SASRec;`d_col=32` 为项目冻结规格。
- 原始 Sentence-T5 逐维跨商品方差约 **2.6e-7**,首步 Adam 即令码本退化(活跃码 1–9)。最小修复:输入逐维 z-score + 每分支 `BatchNorm1d(track_running_stats=False)`(评估用当前 batch 统计),不改机制方程;修复后 1 epoch collision 0.0501、活跃码 248–256。
- 导出在 checkpoint 写完后于 **CPU** 复算同一前向,消除 GPU near-tie 造成的 25 条 L3 差异;重载差异 **0**。

## 2. 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_flexcode_rq/tests -q`:**7 passed**。
覆盖:g 单调与预算和、掩码归一/`τ_m→0` 硬分配、CCA 正负例、λ=0 退化为双 RQ-VAE、CCA 作用于解码向量、导出/重载一致、3 步/epoch。

## 3. 1-epoch scale audit

`results/research/issue980/scale_audit.json`(3 steps):

|项|值|
|---|---|
|losses|reconstruction **1.992149**;quantization 0.841816;CCA 8.039007;lb 0.035395;smooth 3.02e-6|
|grad share|reconstruction **0.771106**;quantization 0.031799;CCA 0.168834;router 0.028261|
|post|collision **0.050091**;占用 `[255,256,248]`;reload **0**|

CCA 原始量级高于重建是不同空间的 MSE/InfoNCE 不可直接比较,已在 `imbalance_note` 说明;加权后梯度占比以重建为主。

## 4. 80-epoch dynamics sentinel

`results/research/issue980/sentinel/sentinel.json`(80 epochs、3 steps/epoch):

|分支|活跃码 L1/L2/L3|K_eff L1/L2/L3|perplexity L1/L2/L3|
|---|---|---|---|
|语义|194/208/232|18.837/17.354/14.305|87.99/119.79/168.52|
|协同|253/255/256|33.507/17.179/11.405|195.81/237.25/229.44|

- 混合 SID collision **0.065108**;占用 `[253,256,240]`;checkpoint 重载 **0/9,922**。
- `K_eff` 最小 11.405 > 1.1,无码本坍缩;collision 0.065 < 0.40。
- 趋势:epoch 1 loss 3.6663/collision 0.00343;epoch 80 loss 3.0570/collision 0.06481。

## 5. v2 证据与审计

- 证据:`results/research/issue354/mechanism_evidence/TIGER_2018_flexcode_rq/alignment/10a204522eaa__3288fc1c076d__arXiv_2511.20673v1.json`(`genrec.alignment/2`,`ALIGNED`,7 behaviours)。
- `parameter_alignment` 四键 + `tau=0.1`、`lambda_cca=0.1`、`lambda_lb=0.01`、`lambda_smooth=0.01`、`tau_m=0.1`、`budget_split={CF:floor(g*3), SEM:3-floor(g*3)}`。
- `python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo . --all` → **FlexCode ALIGNED,全仓 28/28 ALIGNED**。

## 6. 边界

未建正式 Stage2/Stage3,未调参、未多种子;1-epoch 与 80-epoch 仅为诊断。
