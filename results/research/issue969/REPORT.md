# Issue #969 GrIS / RQ-GAE v2 对齐报告

日期:2026-12-09。对象:`stage2_RQ-VAE/reproduce/TIGER_2018_grisrq_rq`。仅实现与对齐证据,未启动正式 1000-epoch Stage2 或 Stage3。

## 1. 论文与官方代码

- 论文:`arXiv:2610.01533v1`(`reprodce_data/md/28_GrIS.md` L145–191、L250);RQ-GAE 实例。
- 官方代码:`reprodce_data/code/graph-informed-sids/` @ `86223e528ccd`;APPNP 在 `gensid/datasets_module.py`(`APPNP(K=10, alpha=0.1)` + `gcn_norm`),图损失在 `gensid/models/rqvae.py::graph_loss`。
- 机制:训练序列相邻共现图(权重=计数)→ APPNP 输入;RQ 核心不变;`L = L_RQ + β L_graph`,`L_graph` 为 batch 子图上的加权邻域 softmax(`τ=0.1`、`num_anchors=1024`、`β=0.001`)。

## 2. 实现

|项|值|
|---|---|
|图|115,364 条无向边 / 230,728 有向;总权重 1,717,992;训练序列 `history+target` 相邻对|
|APPNP|`Â=D^-1/2(A+I)D^-1/2`,`H←(1-α)ÂH+αH0`,`α=0.1`,`K=10`;与 PyG `APPNP`/`gcn_norm` 对照最大误差 **1.19e-7**|
|RQ 核心|`model/layers.py`、`losses/*`、`distances/*` 与冻结基线 **逐字节一致**|
|更新|每 mini-batch AdamW + scheduler(3 步/epoch,3000 步);batch 4096|
|图损失|行归一化权重 + 归一化潜表示 + 对角 mask;无邻居锚点返回 0|
|导出|硬最近邻、3 码 + 第四位 collision counter|

### 坍缩修复(按 Issue 记录)

1. 原始权重使 `L_graph≈162`、梯度占比 999,哨兵 collision 0.995。对 APPNP 输出做标准化,并将图权重按行归一化(作者代码保留的 `w / w.sum` 注释),`L_graph≈7.43`,哨兵稳定。
2. β=0 与 Sinkhorn-off 探针仍坍缩(50-epoch collision 0.47–0.59),确认根因是 per-batch AdamW 在 lr 1e-3/1e-4 下的 RQ 动力学;lr 降到 **1e-5** 后 50-epoch collision 0.155。该 lr 作为可放松耦合项登记(论文 1e-3 → 候选 1e-5)。

## 3. 测试

`genrec_env_v2/bin/python3.9 -m pytest stage2_RQ-VAE/reproduce/TIGER_2018_grisrq_rq/tests -q` → **7 passed**。

覆盖:APPNP 与 dense/PyG 参考、图构造与对称权重、图损失与 NumPy、无邻居锚点、β=0 时总损失等于 RQ、per-batch 步数、硬导出/重载一致。

## 4. 1-epoch scale audit

`results/research/issue969/scale_audit.json`

|项|值|
|---|---|
|reconstruction|0.95911|
|quantization|0.03390|
|graph|7.42723|
|grad share(recon/quant/graph)|0.9918 / 0.0482 / 96.73|
|collision|0.008970|
|active|256 / 256 / 256|
|perplexity|177.07 / 184.15 / 190.67|
|K_eff|1.4888|
|reload|0|

失衡核查:`normalization_checked=true`;图项已行归一化且 β=0.001,损失占比 0.0074;梯度占比高是因为 RQ 重建/量化梯度在共享参数上近乎抵消;已通过输入标准化与 lr 调整稳定 50-epoch 哨兵。

## 5. 50-epoch 动力学哨兵

`results/research/issue969/dynamics_sentinel.json`

|epoch|collision|raw_unique|
|---|---|---|
|5|0.010|9,824|
|10|0.013|9,796|
|20|0.045|9,472|
|30|0.080|9,129|
|40|0.067|9,260|
|50|**0.1555**|**8,379**|

终点:active `[214,250,247]`,perplexity `57.14/132.15/152.75`,`O_pi=0.7851`,`K_eff=1.2737`,`collision=0.1555`,checkpoint 重载差异 **0**。collision < 0.40、K_eff > 1.1,未触发退化门槛。

## 6. v2 对齐证据

- 候选提交 `d555669a7815`;source_digest `d08ac4e8…adee2`;config `49d265f0…15eb1`。
- 证据:`results/research/issue354/mechanism_evidence/TIGER_2018_grisrq_rq/alignment/d555669a7815__49d265f0deb3__arXiv_2610.01533v1.json`
- 参考工件:`md/28_GrIS.md`、`code/.../datasets_module.py`、`code/.../models/rqvae.py`(sha256 已登记)。
- `adaptation_level=approximate_adaptation`;`information_loss`:RecDMoN 未实现、单文本视图、码本 4×256→3×256×32、20k→1000 epoch、batch 1024→4096、图权重行归一化、输入标准化、lr 1e-3→1e-5。
- `audit_ten.py --all`:**GrIS / RQ-GAE [ALIGNED]**,全仓 **26/26 ALIGNED**。

## 7. 判定

机制在真实训练/导出路径上完成对齐,判 **ALIGNED**。未启动正式 Stage2/Stage3;实验记录留空。
