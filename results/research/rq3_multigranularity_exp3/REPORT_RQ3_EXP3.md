# RQ3 实验三报告：多粒度结构监督的生成式推荐价值（Instruments）

数据：Amazon-2018 Instruments；四组 A–D 均使用实验二重新训练得到的固定结构表示目标，经相同 RQ-VAE 生成 SID、再由冻结 T5 协议完成最终推荐评估。唯一变量为几何空间（欧氏/双曲）与多粒度关系监督（无/有），RQ-VAE 架构、码本大小、量化层数、结构监督损失权重、训练配置及 T5 训练配置全部一致。

## 表 5：不同几何空间与多粒度关系监督下的生成式推荐性能

| 组 | 结构监督方式 | R@5 | R@10 | N@5 | N@10 |
|---|---|---:|---:|---:|---:|
| A | Euclidean + next-item ranking | 0.0800 | 0.0996 | 0.0669 | 0.0732 |
| B | Hyperbolic + next-item ranking | 0.0776 | 0.0968 | 0.0654 | 0.0715 |
| C | Euclidean + next-item ranking + multigranularity relation supervision | 0.0804 | 0.0990 | 0.0678 | 0.0738 |
| D | Hyperbolic + next-item ranking + multigranularity relation supervision | 0.0774 | 0.0956 | 0.0662 | 0.0721 |

**分析（表 5）：**
- C vs. A：多粒度关系监督使欧氏表示的 R@10 变化 -0.0606pp，R@5 +0.0404pp；预期方向 C > A 未成立。
- D vs. B：多粒度关系监督使双曲表示的 R@10 变化 -0.1171pp，R@5 -0.0202pp；预期方向 D > B 未成立。
- D vs. C（相同监督下双曲相对欧氏的额外价值）：R@10 差值 -0.3431pp，R@5 差值 -0.2947pp；预期方向 D > C 未成立。
- D vs. A：完整多模体双曲+多粒度关系监督相对原始欧氏的 R@10 差值 -0.4037pp，R@5 差值 -0.2543pp；预期方向 D > A 未成立。

## 对照关系与指标差值

| 对照 | 假设/问题 | R@5 Δ(pp) | R@10 Δ(pp) | N@5 Δ(pp) | N@10 Δ(pp) | 方向是否满足 |
|---|---|---:|---:|---:|---:|---|
| C_vs_A | C > A: 多粒度关系监督是否改善欧氏表示的推荐价值 | +0.0404 | -0.0606 | +0.0858 | +0.0582 | 未满足（保留负向/不一致结果） |
| D_vs_B | D > B: 多粒度关系监督是否改善双曲表示的推荐价值 | -0.0202 | -0.1171 | +0.0815 | +0.0537 | 未满足（保留负向/不一致结果） |
| D_vs_C | D > C: 相同监督下双曲空间是否具有额外推荐价值 | -0.2947 | -0.3431 | -0.1598 | -0.1730 | 未满足（保留负向/不一致结果） |
| D_vs_A | D > A: 完整多模体双曲+关系监督是否优于原始欧氏方案 | -0.2543 | -0.4037 | -0.0741 | -0.1148 | 未满足（保留负向/不一致结果） |

**分析（对照）：**
本表保留所有真实结果，不因预期方向调整结论。重点看 D vs. C：在相同多粒度关系监督下，它独立检验双曲几何是否带来额外推荐收益；同时核对 C vs. A 与 D vs. B 是否说明关系监督本身的推荐价值，以及 D vs. A 是否说明完整方案相对原始欧氏方案的价值。

## 参考结果一致性核查

按要求先核查 A/B 已有参考结果是否可直接复用：只有结构监督目标与训练配置完全一致（目标文件 SHA/digest 一致）时才复用，否则重新训练。核查结果如下：

| 参考组 | 参考 variant | 是否直接复用 | 核查结论 |
|---|---|---|---|
| reference_euclidean | TIGER_2018_motifgraphsid_v3_rq | 否 | Target file SHA/digest differ (max_abs coordinate delta 1.65e-6), so strict target-identical reuse is not met; retrained A under the same frozen protocol. |
| reference_hyperbolic | TIGER_2018_motifgraphsid_rq3_hyperbolic_rq | 否 | Target file SHA/digest differ (max_abs coordinate delta 1.76e-2; new B adds calibrated logit temperature and shared controlled-protocol setup), so B was retrained rather than reused. |

结论：A/B 参考结果绑定的目标文件与新实验 A/B 目标并非逐字节一致，因此四组 A–D 全部按相同冻结协议重新训练 RQ-VAE 与 T5，避免把目标微小差异或旧双曲配置差异混入对照。

## 配置一致性

- Stage2 源码树：四组均从冻结 MotifGraphSID v3 RQ-VAE 树克隆，只改 ARM_NAME、目标绑定常量及接线测试身份；RQ-VAE 架构、码本 `(256,256,256)`、坐标维度 32、seed 42、1000 epochs、4 卡配方、结构监督权重 0.05 与 Huber delta 1.0 完全一致。
- 双曲组 B/D 使用实验二训练得到的原点对数映射切空间向量作为固定结构监督目标；Stage2 只做固定 readout 目标监督，不在 RQ-VAE 中再次引入双曲几何。
- Stage3 四组均经 `mcp__stage3_start` 走冻结 `stage3_T5Train/train_HG-Rec.py`（150 epochs、seed 42、beam size 20、严格确定性），仅 SID 输入不同。
- 本报告只关注最终生成式推荐性能；SID 前缀共享率、码本利用率与量化前后关系保留情况留待 RQ4 分析。

## 复算与证据

- 聚合脚本：`tools/research/rq3_multigranularity_exp3.py`
- 结果 JSON：`results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json`
- 实验 manifest：`results/research/rq3_multigranularity_exp3/manifest.json`
- 各组 Stage2 metrics 记录位于 `results/stage2_RQ-VAE/<arm>/stage2_metrics/<sid_sha256>.json`（写出于读取 Stage3 成绩之前）
- 本轮所有判断只基于上述持久化 artifact，未修改冻结 Stage3 协议。
