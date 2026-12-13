## 背景: #1146 零训练 ceiling 已通过

- #1146 用冻结 Phase 1 Stage3 checkpoint(`e9d01a7f...`)、SID(`221404d6...`)、graph(`775f99b7...`)完成 inference-only beam-20 导出,24,772 条查询,`hits@10=2,136` 严格复现。
- 候选 dump SHA-256 `8f475f4a...`;真正 beam 候选的 `hits@20=2,657`,`headroom=521`,满足 `headroom>=300` 且 `hits@20>2,136`。
- 证据:`results/research/issue1146/{EXPORT_CHECK.json,CEILING.json,REPORT.md}`。

## 本 Issue 的唯一任务:带符号 F_orth 的秩先验重排比较(禁训)

### 固定输入

- Phase 1 checkpoint `.../Dec-10-2026_05-53-27/HG_Rec_best.pth`, SHA `e9d01a7f...`
- Phase 1 SID `_runs/stage2_e470.../result/item_sids.json`, SHA `221404d6...`
- graph `assets/behavior_graph_2018/forward.npz`, SHA `775f99b7...`
- top-20 dump `results/research/issue1146/export/candidate_dump.jsonl`, SHA `8f475f4a...`
- 查询数 24,772;Phase 1 no-rerank `hits@10=2,136`。

### 先验与合并(冻结实现)

```text
F_ij   = 4 - d_i - d_j + 3 T_ij
F_orth = F_ij - mean{F : (min d_i,d_j, max d_i,d_j) identical}
prior(q,j) = signed F_orth(q,j) if edge(q,j) else neutral
borda(q,j) = rank of prior(q,j) among the 20 candidates (descending; ties by item id)
final(q,j) = rank(retrieval_score(q,j)) + borda(q,j)
```

- 只允许秩相加;**禁止** `|F|` 度数代理、带符号指数、可扫描标量、可学习权重。
- 缺失/非邻接边统一中性;实现必须记录 missing 数量。
- 只对已有 20 个候选重排,不新增候选、不改 beam、不改 SID/target。

### 对照与判定

- 基线:Phase 1 no-rerank(2,136)。
- 对照:degree-matched permutation prior,固定 seed `(42,43,44)` × 200 次,共 600;按同一 solver 重排。
- 通过条件(全部满足):
  1. `full > 2,136`;
  2. `full - max_control >= 8` hits;
  3. pooled `p < 0.05`(`p=(1+#{control>=observed})/(1+600)`)。
- 失败 -> 检索侧曲率线关闭,转入图构造/新表示授权;不得调参或重跑。

### 边界

- 严禁 Stage2/SID/Stage3/Stage4/R2 训练、replay、阈值/超参扫描;不改 Stage2 target、SID 或 graph。
- 只允许 inference-only 重排与统计;证据写入 `results/research/issue<本 Issue 编号>/`。
- 候选 dump 与 SHA 必须复用 #1146 的冻结身份,不得重新导出或挑选 dump。
