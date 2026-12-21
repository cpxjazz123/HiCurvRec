# G 组：连续下一商品分布相似度监督实验

## 1. 机制规格

- 目标：替换模体融合阶段的监督信号，保留欧氏空间、三类模体输入、32 维 unit-norm 融合表示、500 epoch / 13 updates per epoch（6500 updates）、AdamW lr=1e-3、wd=1e-4、seed=42、无 candidate next-item ranking table、无额外几何正则。
- 连续监督数据：从训练集交互统计每件商品下一商品分布 \(P_i\)（仅训练集，support>=10，3,087 个商品），定义
  \[
  s_{ij} = \operatorname{clip}\bigl(1 - \mathrm{JS}_2(P_i,P_j), 0, 1\bigr),
  \]
  其中 \(\mathrm{JS}_2\) 为以 2 为底的对数 Jensen–Shannon 散度。
- G 损失：对 3,087 个合格商品的**全部 4,763,241 个非对角商品对**，直接优化模型单位向量余弦相似度与连续目标相似度的 Pearson 相关：
  \[
  \mathcal L_G = 1 - \operatorname{corr}_{i<j}\bigl(\langle h_i,h_j\rangle, s_{ij}\bigr).
  \]
  该损失对尺度和平移不变，避免了在 77% 目标相似度为 0 的稀疏平台上做绝对余弦 MSE 时被 32 维单位球上约 \(1/32\) 的平均平方余弦几何下界主导的问题；不引入离散群组标签、候选排序损失或各向同性正则。
- 确定性：Stage2 MCP `spec=G` 从 exact-hash canonical motif views 生成目标；独立重复构建 2 次逐位一致；target sha256 `48544e0bd56951e8d7bf69d66bcd309002b6562adf083c4bec64fab2fbb9f18d`，content digest `1e4ea1ea845f3caadc4024a894a69d62542ad1d590eea0c831646f30a9d66c8f`。

## 2. 结构表示预检（独立交互）

结构参照与距离均使用独立 valid/test 交互构建；有效秩为 target 坐标协方差有效秩；JSD top-10 为 valid 层级 3,687 个商品上的 10 近邻重叠率（严格排除自身）；多粒度排序正确率为 held-out test 同锚点 `fine < coarse < inter` 联合正确率（seed=42，512 triplets/level/class）。

| 目标 | 有效秩 | valid JSD top-10 重叠 | Pearson(target 距离, valid JSD) | Spearman | test 同锚点联合排序正确率 |
|---|---:|---:|---:|---:|---:|
| Control（确定性 v3） | 25.3139 | 0.05121 | 0.26541 | 0.18288 | 0.32617 |
| E（离散独立关系对） | 3.0254 | 0.03298 | 0.26150 | 0.20646 | 0.33398 |
| F（离散同锚点 triplet） | 3.3073 | 0.03000 | 0.26778 | 0.22012 | 0.34727 |
| **G（连续相似度全对相关）** | **27.8543** | **0.05368** | **0.46147** | **0.34232** | **0.37266** |

结论：G 恢复了 E/F 严重退化的有效秩，并在 all-pair JSD 保真度与独立 held-out 多粒度距离排序上均达到四个目标中最好；满足“先检查结构表示再训练 RQ-VAE/T5”的预检要求。证据：`results/research/motifgraphsid/G_structural_precheck.json`。

## 3. Stage3 RQ-VAE SID（Stage3 MCP，4 卡，1000 epoch，seed 42）

- arm：`TIGER_2018_motifgraphsid_G_continuous_rq`
- run_id：`stage2_e8b5b2de56f14a52b1138600eca93fb7`
- SID sha256：`f76f28a1dec90c437a20d9571f85ff646cefb1387992cd56051ee818bc48eed9`
- Stage2 指标：L1 distinct `150`，L2 distinct `6631`，L3 distinct `9701`，L3 collision `0.022274`，L1 hard ER `0.875141`，L1 positive hit rate `0.124859`，L1 negative hit probability `0.012770`，conditional G3 `0.812469` bits。
- §63 记录在读取 Stage4/T5 分数前已写入：`results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_continuous_rq/stage2_metrics/f76f28a1dec90c437a20d9571f85ff646cefb1387992cd56051ee818bc48eed9.json`。
- 其他记录：target attention 均值（valid）C4 `0.4846` / P4 `0.2739` / K1,3 `0.2416`；训练 support attention 均值 C4 `0.5458` / P4 `0.1770` / K1,3 `0.2772`；同锚点 SID 前缀共享 fine/coarse/inter same-L1 `0.08906` / `0.05938` / `0.00938`。以上均写入 §63 JSON。
- 候选树测试：`18 passed`。

## 4. T5 统一词表与 Stage4 结果

统一 Stage4 token layout：所有对照使用 Control 的布局 `semantic_vocab_size=786, base_user_token=787, eos_token_id=788, vocab_size=789`；Control 既有结果原生即为该布局，直接复用；F 与 G 重新以统一布局运行 Stage4。G/F 的 `test_final.stage3_input_config` 均记录 `vocab_size=789, eos_token_id=788`。

| 模型 | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits | vocab/eos |
|---|---:|---:|---:|---:|---:|---:|
| Control（确定性 v3，复用） | 0.0799693 | 0.0996286 | 0.0669396 | 0.0732017 | 2468 | 789 / 788 |
| F（统一词表重跑） | 0.0765784 | 0.0930082 | 0.0646533 | 0.0699384 | 2304 | 789 / 788 |
| **G（连续相似度）** | **0.0793638** | **0.0997093** | **0.0675175** | **0.0740074** | **2470** | **789 / 788** |

G 相对 Control：R@10 `+0.0081 pp`（2 hits），NDCG@10 `+0.0806 pp`，NDCG@5 `+0.0578 pp`，R@5 `-0.0606 pp`；G 的 R@10 严格高于 Control，但提升幅度很小，属于边际改善而非稳健显著优势。G 相对统一词表 F：R@10 `+0.6701 pp`（full hits +166），说明连续监督相比同锚点离散关系监督恢复了推荐表现。G `test_final`：`results/stage3_T5Train/TIGER_2018_motifgraphsid_G_continuous_rq/logs/Amazon_2018_Instruments/Dec-21-2026_17-56-40/test_final.json`，checkpoint sha256 `9cb69c64c9170f6ef3da0234a891aa70df23c0c0a0f994b9141b6425f5386a54`。F 统一布局 `test_final`：`results/stage3_T5Train/TIGER_2018_motifgraphsid_F_anchor_rq/logs/Amazon_2018_Instruments/Dec-21-2026_18-16-35/test_final.json`（sha256 `b0a71335d25fe222befff2d65c64555fa948e243b4353fffa3e057f5bf519381`，checkpoint sha256 `f0b9c2d6bab3059212fdc029ff54582480b037d441513e38d43db1cf3ec41e4f`）；结果见 `stage4_F_unified_vocab_result.json`。历史 F 旧 778/777 词表结果 `0.0949863` 保留在旧 `stage4_F_result.json`，不用于统一词表对照。

## 5. Stage5 诊断（G vs Control target，`mcp__stage5_collect`）

- validation paired（G vs deterministic Control，目标坐标 cosine top-k）：
  - top1：`+0.1051 pp`（p=0.1674，95% CI `[-0.0323, 0.2507]`）
  - top5：`+1.2372 pp`（p=9.29e-31，95% CI `[1.0188, 1.4353]`）
  - top10：`+2.0417 pp`（p=1.18e-51，95% CI `[1.7829, 2.2964]`）
- SID 层：G L1 distinct `150` / collision `0.98488` / max bucket `287`；L2 `6631` / `0.33169` / `27`；L3 `9701` / `0.02227` / `13`。Control 对应 L1 `49` / `0.99506` / `605`；L2 `4331` / `0.56350` / `43`；L3 `9451` / `0.04747` / `18`。迁移：L1 same fraction `0.00665`（changed `9856`），L2/L3/full changed `9922`。
- target geometry：G effrank `27.8543` vs Control `25.3140`；mean pairwise cosine `0.10658` vs `0.11472`；neighbor overlap@10 `0.23030`；valid mask agreement `1.0`。
- validation SID prefix hit rates（G vs Control）：L1 `-7.5488 pp`（p=1.71e-183），L2 `-1.1343 pp`（p=3.69e-33），L3 `-0.5329 pp`（p=1.12e-15）。
- 证据路径：`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G_continuous_rq/TIGER_2018_motifgraphsid_v3_det_rq/48544e0bd569_7300088a4971/collect.json`。

## 6. 结论

G 组通过直接优化连续 JSD 相似度的全对相关，恢复了表示有效秩（27.85 vs F 3.31 / Control 25.31），提高了独立交互上的连续相似度保真度和同锚点多粒度排序，并在统一词表后使正式 Stage4 T5 `test_R@10` 略微高于 Control（0.0997093 vs 0.0996286，+2 full hits）。因此，将离散多粒度群组目标改为连续分布相似度目标能够解决 E/F 的表示维度退化问题，并给 SID/推荐带来正向但幅度很小的收益；后续 H/I（同锚点连续排序与方差/去相关约束）可在该连续目标基础上进一步检验逐商品关系组织。
