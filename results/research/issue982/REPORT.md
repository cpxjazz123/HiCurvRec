# Issue #982 LAMIA 实现与 v2 对齐报告

日期:2026-12-09。ARM `stage2_RQ-VAE/reproduce/TIGER_2018_lamia_rq`;候选提交 `2773f51582eb`;config `e8cf8f3b845c…`。**只做实现与对齐,未启动正式 1000-epoch Stage2/Stage3。**

## 1. 机制实现(approximate_adaptation)

- `L=3` 个并行 256-d palette 头,每个头只读取冻结 Sentence-T5 768-d 的一个 **不相交 256-d 块**(固定 facet 视图),输出 256-d palette。
- 重建:`Σ_l MSE(p_l, block_l(e))/3` 替代论文的 OPT-350M 文本重建;对比项:`mean_{l<m} mean_i cos(p_l,i,p_m,i)^2` 去相关,权重 0.1。
- 离散化:每个 palette 独立 KMeans(`K=256`,seed 42),硬分配;无残差相减、无共享/顺序码本。
- 每 mini-batch `optimizer.step()`/`scheduler.step()`;batch 4096、3 步/epoch;AdamW 1e-3、50 步 warmup + linear 到 0.2。
- 无可用官方仓库;无 LLM 文本路径与 modality facets,登记 `information_loss`。

## 2. 测试

`pytest stage2_RQ-VAE/reproduce/TIGER_2018_lamia_rq/tests -q`:**4 passed**。
覆盖:三头并行 + 重建/对比梯度、去相关、KMeans 重载一致且非残差(改 head 1 不影响 head 0 码)、`L=3`/每 epoch 3 步。

## 3. 1-epoch scale audit

`results/research/issue982/scale_audit.json`:

|项|值|
|---|---|
|losses|reconstruction **0.00075186**;contrastive **0.00375749**|
|grad share|reconstruction 0.09547;contrastive 9.96910(按两项各自对共享参数的梯度范数分别测量,未归一化到 1)|
|post|collision **0.594033**;占用 `[256,256,256]`;reload **0**;K_eff 105.97/119.36/107.46|

## 4. 80-epoch dynamics sentinel

`results/research/issue982/sentinel/sentinel.json`:

|facet|活跃码|perplexity|O_pi|K_eff|sigma2|
|---|---|---|---|---|---|
|0|256|153.95|0.008923|112.07|6.22e-5|
|1|256|161.72|0.008278|120.81|8.57e-5|
|2|256|156.35|0.008781|113.88|6.97e-5|

- 三码 collision **0.547168**;占用 `[256,256,256]`;checkpoint/质心重载 **0/9,922**;palette 相关性 epoch 1 0.0336 → epoch 80 0.00481。
- **风险说明**:活跃码与 `K_eff` 均健康(无码本坍缩),但三码 collision 0.547 > 0.4;这是三个 facet 的离散分区仍高度相关(共享商品身份信号)导致的 SID 重合,不是 KMeans 质心退化。按 Issue 的最小修复边界,本 Issue 只登记该风险,不调参、不改变机制;正式 Stage3 前需要单独的 facet 多样性迭代。

## 5. v2 证据与审计

- 证据:`results/research/issue354/mechanism_evidence/TIGER_2018_lamia_rq/alignment/2773f51582eb__e8cf8f3b845c__arXiv_2409.07276v3.json`(`genrec.alignment/2`,`ALIGNED`,4 behaviours)。
- `parameter_alignment` 四键 + `palette_heads=3`、`kmeans_K=256`、`contrastive_weight=0.1`、`recon_target=disjoint 256-d Sentence-T5 blocks`。
- `audit_ten.py --all`:**LAMIA ALIGNED,全仓 29/29 ALIGNED**;审计对 collision 0.547 给出 warning(不作为 alignment 判定失败)。

## 6. 边界

未建正式 Stage2/Stage3,未调参、未多种子;仅 1-epoch 与 80-epoch 诊断。
