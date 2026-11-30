# Issue #341 — RUN_LOG

## Frozen issue identity

- issue #341, title "Analysis: compare training hard negatives with actual L2 beam competitors in #340"
- body sha256 `3d20b79df4f1c55435d126eb36336fb0b95340e7db4859ede791f9c99f0be17f`, length 957
- frozen at 2026-11-30

## INFRA_MODE

`FROZEN` — issue #341 未授权新建/修复公共 Infra；只复用 #340 的 Stage2/Stage3 产物、既有
`decode_trace.py` 只读重放接口与 `tools/iteration/*` 分析接口。

## Training decision

**No training** — the issue is analysis-only: "只复用新框架 2018、seed 42 的已有 Stage2/Stage3 产物，
不重训、不改变正式 beam 或 SID." All acceptance evidence is recomputable from existing artifacts.

## Acceptance checklist (verbatim from the issue)

| id | requirement | criterion |
|---|---|---|
| C1 | 身份核验：主对照 hardT 与 hardC，R2 132–133，以完整哈希确证对应关系 | R2 ledger 132/133 的完整 SHA-256 与本地五件套逐文件一致 |
| C2 | 先复现 target_rank 和 R@10（0.095632、0.095874），逐样本核对 24,772 条记录 | 24,772/24,772 global_row 对齐；rank 不一致 0；R@10 = 0.095632/0.095874 |
| C3 | 从冻结训练样本表还原锚点、正目标、两组实际额外难负商品及普通负商品，核验 ID、回退及覆盖；以预测时最后一个历史商品和真实目标为主键；精确匹配/仅锚点/前缀级分别报告，明确分母；测试结果不得回写训练选样表 | 表文件 sha256 绑定 `TABLES_340.json`；ID/回退/覆盖统计；三个子集的明确分母 |
| C4 | 分析真实 L1 已入 beam 的样本；单列两组均保留真实 L1、闭合三角形及正确 L2 被剪枝的行；提取同父 L1 下得分超过真实 L2 且实际占据候选位置的竞争 L2；单列跨 L1 剪枝、同分及真实前缀非法；缺得分可只读评分并标注 | 竞争 L2 提取脚本 + 分层表；重放排名与存档一致 |
| C5 | 训练负商品映射到最终冻结 SID 的 L1/L2；比较训练参考 SID 与最终 SID 的映射变化；逐商品重合与前缀重合分开；beam 只有前缀时不声明商品级命中；按相同预算/合法池/父前缀大小/频率构造确定性匹配普通负样本参照；报告重合率、抢占频率、覆盖、按用户配对区间、相对参照增量 | 映射表 + 参照表 + 区间 |
| C6 | 重合与正确 L2 存活/完整 SID 存活/商品 Top10 对账；区分选样不匹配、训练后前缀变化、信号覆盖不足、不能识别 | 四类归因表 |
| C7 | 交付身份核验、逐组与分层重合表、复算脚本和结论；说明是否有充分依据设计下一项机制实验 | VERDICT + 脚本 + issue 评论 + commit |

## Mechanism scope of this round

Pure analysis. No Stage2/Stage3 source changes, no SID/beam changes; only `results/research/issue341/`
scripts and evidence. Existing `decode_trace.py` is used read-only; the competitor extraction is a
new read-only analysis script that calls the same trainer/beam code paths without modifying them.
