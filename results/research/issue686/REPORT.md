# Issue #686 — QuaSID 协同正对改为用户级 Swing

## 固定身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq/` |
| 修复前候选 | `1f00a92179460c9a14b2eed09afdd9e89e8360bc` |
| 配置 SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |

## 偏差与修复

- 旧 `swing_pairs` 只按每行 `seen_history` 的有序共现对去重,不使用用户身份、共同用户、交集惩罚与用户权重。
- 新 `_interaction_sets`:按 `user` 聚合训练划分中的 `history ∪ seen_history ∪ target`,跨重复前缀去重。
- 新 `swing_scores` 实现 Swing arXiv:2010.05525 式 (2):
  `s(i,j)=Σ_{u<v∈U_i∩U_j} w_u w_v/(α+|I_u∩I_v|)`,`w_u=1/√|I_u|`,α=1;unordered 用户对只计一次(与论文示例一致)。
- 最小规则:正支持 = 至少两个共同用户(工业清洗阈值未公开,不臆造);按分数降序、商品 id 升序;方向取对称的 canonical `trigger<target`。采样预算、双塔/CVPM/HaMR 系数与 margin 不变,不向损失加入 Swing 权重。

## 实测

真实 `train.parquet`(24,772 用户、9,913 商品、平均 6.32 项/用户):

| 项 | 值 |
|---|---|
| 正支持 Swing 正对 | 74,637 |
| 计分耗时 | 3.6 s |
| 旧路径有序共现对 | 643,702 |
| 仅旧路径有(无 ≥2 共同用户) | 588,701 |
| 仅 Swing 有 | 19,636 |
| 最高分示例 | `(104,107)` 27,233.01;`(164,165)` 20,040.07 |

小表对照:单用户共现无 Swing 正对;两用户 `{10,11,12}`/`{10,11}` 的 `(10,11)` 分数 `1/(3√6)`;两个候选按分数排序;同用户重复前缀不重复计用户关系;独立公式实现逐项误差 0。

同一批 2048 个入选正对全部来自计分表;首 128 对同一张 `(trigger,target)` 张量同时进入式 (7) 与 CVPM(双向掩码为 0,两侧梯度非零)。

## 回归

- QuaSID 测试 12/12 通过(新增 5 个 Swing 测试);#657 的同 trigger 假负例掩码、双塔双侧梯度、CVPM 同商品/双向正对、HaMR full collision hinge 全部复核。
- 相对基线 `1f00a92`,仅 `quasid.py` 与 `tests/test_swing_pairs.py` 变更;残差量化与 SID 导出路径逐文件未动。
- 整组审计 10/10 ALIGNED。未运行完整 Stage2/Stage3。

## 证据

`results/research/issue686/alignment_check.py`、`swing_check.py`、`swing_scores.json`;对齐证据 `results/research/issue354/mechanism_evidence/TIGER_2018_quasid2_rq/alignment/1f00a9217946__00ed04f4b50e__issue686.json`。
