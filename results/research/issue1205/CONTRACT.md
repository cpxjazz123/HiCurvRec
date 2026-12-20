# Issue #1205 冻结分析合同

- 日期：2026-12-20（执行时）
- 模式：`INFRA_MODE = FROZEN`（Issue 未授权修改公共 Infra；本 Issue 只做只读复用、分析脚本、测试与证据）
- 数据：Amazon 2018 Instruments，复用 RQ2 的 24,772 个测试事件与七组正式 per-sample Top-10 hit NPZ
- 训练：**不重新训练 RQ-VAE/T5，不调用 LLM，不改变模型输出**；仅复用现有 NPZ 与 `train.parquet` / 测试元数据 / 内容嵌入
- 先冻结本计划，再读取任何新的分组结果；既有测试集已经用于探索，本分析标记为探索性机制分析

## 1. 输入与对齐

固定输入：

- `results/stage0_build_parquet_2018/train.parquet`：仅用于行为统计、阈值、支持度与回归控制变量
- `results/stage0_build_parquet_2018/test.parquet`：按 global_row 顺序的 24,772 个测试事件；事件锚点 `A = history[-1]`，真实目标 `B = target`
- `results/research/rq2_full_pipeline/per_sample/{tiger,full_graph,p4,k13,c4,uniform_fusion,task_fusion}_top10_hits.npz`
- `results/research/rq2_full_pipeline/rq2_full_results.json`：官方总体命中数与 `groups` 元数据
- `dataset/Amazon_2018_Instruments/{metadata.attributes.jsonl, meta_Musical_Instruments.json.gz}`、`stage1_GeneEmbedding/output_2018/sentence_t5.npy`：实际可取得的商品内容与属性元数据

强制对齐断言（失败即停止）：

1. 七个 NPZ 的 `global_row` 完全一致且等于 `0..24771`，长度等于 `test.parquet` 行数；
2. 七个 NPZ 的 `target_item` 完全一致且逐行等于 `test.parquet` 的 `target`；
3. `hit_top10` 形状一致、为布尔值；记录每个模型的命中总数，必须逐项等于官方 `rq2_full_results.json` 中对应 group 的 `formal.layer_hits.full` 与 `diagnostic_predictions.predicted_hit_at_10`；
4. 输出所有输入文件的 SHA-256、行数、重复购买/未见商品对/缺失统计。

## 2. 八个关系特征（沿用已实现定义）

直接复用 `tools/research/rq2_relation_preference.py` 的已实现特征函数与资源加载逻辑，不改变语义：

1. `semantic_cosine`：768 维归一化内容嵌入余弦相似度；
2. `category_distance`：类别层级路径距离 `(len_a + len_b - 2*LCP) / (len_a + len_b)`；缺失为 NaN；
3. `brand_same`：归一化品牌相同为 1、不同为 0，任一缺失为 NaN（类别变量）；
4. `price_log_ratio`：`abs(log(price_A / price_B))`（解析实际 metadata 价格）；缺失为 NaN；
5. `copurchase_lift`：训练集用户最后一行唯一商品序列的共购 Lift `cooc_users * n_users / (item_users_A * item_users_B)`；无共购为 0（重尾，后续分组用 `log1p`）；
6. `neighbor_jaccard`：共购邻居集合 Jaccard；无共同邻居或空集为 0；
7. `next_dist_similarity`：训练集 `(history[-1], target)` 出边经验下一商品分布的 `1 - sqrt(JSD_base2)`；任一商品无出边分布为 NaN；
8. `transition_directionality`：`abs(P(B|A) - P(A|B))`，训练集 `(history[-1], target)` 有向转移统计；无转移为 0。

行为统计仅从 `train.parquet` 构建；**不使用测试或验证交互**计算特征、阈值或支持度。

## 3. 任务一：固定阈值直接分层

- 有效训练对：沿用现有实现，`train.parquet` 全部 131,837 行的 `(history[-1], target)`；阈值只看训练特征的非缺失值。
- 连续变量（`semantic_cosine`, `category_distance`, `price_log_ratio`, `copurchase_lift`, `neighbor_jaccard`, `next_dist_similarity`, `transition_directionality`）：
  - `copurchase_lift` 的正值先做 `log1p` 变换；其余连续变量保持原值；
  - 对**所有连续特征**统一按精确值 `0` 独立划出 `zero` 组（即使训练转移中恰好没有零值，如共购 Lift；这只固定零值边界，不使用测试分布）；阈值只对训练集严格非零值使用 `np.quantile(..., [0.25, 0.5, 0.75], method="linear")` 计算；
  - 对阈值去重并按 `<=` 划成最多 4 个非零分位组（`Q1..Q4`；若去重后边界不足，则自动合并为对应数量的组；若所有非零值相同则只有一个 `nonzero` 组），绝不使用测试分位数；
  - 缺失值若存在则单独成 `missing` 组，并在所有表中报告缺失率。
- 类别变量 `brand_same`：按原始取值 `0` / `1` 分组，缺失为 `missing`。
- 组名、阈值、训练/测试组样本数保存在 `thresholds.json`。分组互斥且覆盖全部测试事件。
- 低支持度定义（预先固定）：某组测试事件数 `n < 30` 或可识别目标商品数 `< 10` 记为 `low_support=true`。所有组仍在表 1 和 JSON 完整输出，但主交互检验只使用 `low_support=false` 的组；同时输出包含低支持组的事后敏感性结果（若可估）且不作为主结论。
- 每个特征组输出：样本数、可识别目标商品数、七个模型 Recall@10、三个单模体相对完整共购图的差值（百分点）、三个单模体两两的 discordant hits（m-only / n-only）及均值差。融合与 TIGER/完整共购图为补充，不替代三单模体主比较。

## 4. 任务二：全局交互检验（主分析）

对每个特征 f（8 个）和每个单模体对 (m, n) ∈ {(P4,K13), (P4,C4), (K13,C4)}（共 24 个主检验）：

- 事件级配对差 `D_mn(e) = H_m(e) - H_n(e) ∈ {-1,0,1}`；
- 在支持度合格的组 g 上拟合 `D ~ group_g`（无额外协变量；组内均值即 OLS 系数）；以 `target_item` 为聚类（同一目标商品 B 为同一 cluster）计算稳健三明治协方差（有限样本校正 `G/(G-1)*(N-1)/(N-K)`），对“所有组均值相等”做整体 Wald 检验，得到原始 p；
- 效应量预先定义为支持组均值的范围 `range_pp = 100 * (max_g mean_g(D) - min_g mean_g(D))`；95% CI 由按 `target_item` 聚类重采样的 percentile bootstrap（固定种子 `20261220`，B=1000）给出；所有组均值也报告同法 95% CI；
- 若支持组数 `< 2` 或可识别 cluster 数 `< 2`，明确输出 `NOT_ESTIMABLE`，不伪造 p；
- 对 24 个主检验的原始 p 做 Holm 校正（family size=24；缺失 p 不参与并记录）；
- 输出所有特征×模体对的组均值、组间差异、m-only/n-only discordant 计数与 p；不以“某组显著/另一组不显著”替代整体交互检验。

## 5. 任务三：固定目标商品的购买上下文分析

对每个特征 f 和每个单模体对 (m,n) 单独估计（预先固定行）：

1. 特征建模变换：`copurchase_lift` 用 `log1p`，其他连续特征保持原值；连续特征用训练集非缺失均值/标准差标准化（`brand_same` 保持 0/1，不标准化）；缺失事件从该特征模型中排除并报告覆盖率。
2. 控制变量（均取训练/测试上下文中实际可得的量）：来源商品流行度 `log1p(item_user_counts[A])`、历史长度 `len(history)`、来源商品训练转移支持度 `log1p(source_counts[A])`。目标商品身份用 `target_item` 固定效应；目标层的流行度/支持度被固定效应吸收，不额外加入。
3. 可识别事件/目标：仅保留同一 `target_item=B` 内至少有 2 个该特征有效事件、且特征在目标内方差 `>1e-12` 的目标（`brand_same` 要求同时出现 0/1）；这些目标内的有效事件全部进入估计。报告整体覆盖率、有效事件数、可识别目标商品数、有限特征覆盖率。
4. 在可识别样本内对 `D_mn`、特征和三个控制变量分别做目标内去均值，拟合 `D_tilde = beta_f * f_tilde + beta_c1*c1_tilde + beta_c2*c2_tilde + beta_c3*c3_tilde`；`beta_f` 为固定目标效应下的关系特征交互斜率，标准误按 `target_item` 聚类稳健（有限样本校正），95% CI 用正态近似，原始 p 为双侧 Wald p；连续特征效应量报告为百分点/1 训练标准差，`brand_same` 报告 same-vs-different 百分点差。
5. 固定目标 24 个检验分别做 Holm 校正（family size=24）；只有固定目标结果支持且效应量可靠时才在结论中强调稳健交互；固定目标结果不替代主分析，也不把按目标分层总体模型比较当作交互检验。

## 6. 案例与图

- 案例触发规则：当某特征×模体对在主分析 Holm p<0.05 或固定目标 Holm p<0.05 时，才生成该对案例；否则 `cases=[]` 并明确记录未触发。
- 案例抽样固定规则：在主分析显著且主分析支持组中，按组均值 D 选最高/最低两个极端组；对最高组按 `global_row` 升序取最多 2 个 m-only 命中事件（D=+1），对最低组按 `global_row` 升序取最多 2 个 n-only 命中事件（D=-1）；若不足则如实少取。展示标题、类别、品牌、价格、8 特征值、用户最后历史商品、真实目标、七模型命中与所属组；不推断真实购买动机，不将关系特征等同于功能互补/替代/适配标注。
- 图：为八个特征各做一个子图，x 轴为固定分组（标签含样本量 n），y 轴为相对完整共购图的 Recall@10 差值（百分点），三条曲线为 P4/K13/C4，带 target-item cluster bootstrap 95% CI 误差棒；输出 SVG 并记录数据 JSON。图只作描述，不做选择性地只画显著特征。

## 7. 多重性与结论判据

- 主分析 family：8 特征 × 3 单模体对 = 24 个整体交互检验；报告 raw p 与 Holm 校正 p，报告效应量（百分点范围）、95% CI、支持组数、样本量与低支持标记。
- 固定目标 family：8 特征 × 3 单模体对 = 24 个斜率检验；报告 raw p 与 Holm 校正 p、斜率效应量/95% CI/覆盖率/可识别目标数。
- 只有同时满足：可靠效应量、主分析 Holm 校正显著（或至少有明确校正后证据）且固定目标方向与显著性支持，才声称“不同模体具有不同的关系预测偏好”。不要求最优模体发生互换；若不存在，完整报告负向结果，保留既有命中互补性结论，不将非显著结果包装成支持。
- 所有完整分组统计、阈值、缺失、对齐、discordant 计数、案例与统计量保存 JSON/补充表；报告坚持一张表紧跟一段分析。

## 8. 工程检查

- 先写失败合约测试（TDD red），再实现并运行正式分析；测试至少覆盖：
  1. 输入对齐、七个 NPZ 与官方总体命中数守恒；
  2. 阈值只由训练特征决定（测试特征变化不改变阈值）；
  3. 分组合法与总体 hit 数守恒；
  4. 配对差 D 与 discordant 计数正确；
  5. 合成数据区分“所有模型共同变好（D 无变化）”与“关系特征改变相对优势（D 有变化）”；
  6. 固定目标去均值/目标固定效应能恢复目标内交互斜率，且不把目标间总体难度误判为斜率。
- 正式运行保存命令、日志、退出码、版本与耗时；不重跑已有冻结 RQ2 Stage3 训练，不新建公共 Infra。
