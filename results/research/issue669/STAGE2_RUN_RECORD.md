# Issue #669 — QINCo 最终对齐版本实跑记录(2026-12-05)

对齐结论见 `results/research/issue354/mechanism_evidence/TIGER_2018_qinco3_rq/alignment/d5b48392f9d5__41abb9add194__issue669.json`(ALIGNED)。本文件记录 #669 要求的最终版本实跑;**指标/训练失败不改变对齐判定**。

## 版本

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq` |
| 最终对齐提交 | `d5b48392f9d58568808f839cbfa9d2b1251be045`(残差 MLP 无偏置) |
| 历史基线 | #668 `a230045e752afc55dcecb6d16deaa80af3668319`;其两阶段数据保留为历史实验 |
| 配置 | `VQ_TYPE=qinco`,1000 epoch,seed 42,global batch 4096 |

## 最终 Stage2 尝试(失败)

| 项 | 值 |
|---|---|
| run_id | `stage2_f92fedfc2c384e97968612d214533cd4` |
| 协议 | world_size 1(单卡分支),global batch 4096,1000 epoch,seed 42 |
| smoke | PASS;one-epoch collision `0.928442`(levels 256/14/39),stage3 gate REFUSED(预期) |
| 训练 | 到达 epoch 49 后由树内塌缩守卫中止:`RuntimeError: QINCo SID degenerated: per-level unique codes [1, 3, 4]` |
| 状态 | `exited_incomplete`;无 `item_sids.json` / checkpoint / SID 导出 |
| 结论 | 冻结配方下最终对齐版本无法产出有效 SID,Stage3 无法启动;按失败如实记录,不调参、不重跑(§19g) |

## 说明

- 该失败发生在真实训练路径,不是机制对齐问题:因子对齐证据仍为 `ALIGNED`(基础码字顺序、无偏置残差 MLP、选码/重建/梯度)。
- #668 的 `a230045e7` 版本两阶段数据(SID `14c4c127…`、collision 0.9985 waived、R@10 0.08356、R2 358)保留为历史实验,不替代本最终版本。
- 未进行 Stage3;无 decode trace / R2 新增条目(无有效 SID)。
- 完整日志:`results/stage2_RQ-VAE/_runs/stage2_f92fedfc2c384e97968612d214533cd4/TIGER_2018_qinco3_rq/result/logs/train_migrated.log`。
