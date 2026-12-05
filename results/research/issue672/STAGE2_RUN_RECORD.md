# Issue #672 — QINCo 已对齐版授权实跑记录(2026-12-05)

候选身份与 #672 授权一致:树提交 `ec5d9833315d88069e850d6eebe9131159a85f7a`,配置 SHA-256 `41abb9add1949711abbae66d85a0393d6be4f22b60dd4751564dc36a8263ace9`,`VQ_TYPE=qinco`;证据快照 `0cee288bd9d6ae3fa828dfc3fa9d9159322ececb`。

## Stage2(唯一一次授权运行)

| 项 | 值 |
|---|---|
| run_id | `stage2_fe77302aabb940f2942c847f2906f1c0` |
| 协议 | 单卡,global batch 4096,1000 epochs,seed 42;冻结 Amazon-2018 输入 |
| smoke | PASS;one-epoch collision `0.928845`(levels 256/14/37),gate REFUSED(预期) |
| 训练 | 到达 epoch 49 后由树内塌缩守卫中止:`RuntimeError: QINCo SID degenerated: per-level unique codes [1, 3, 5]` |
| 状态 | `exited_incomplete`;无 `item_sids.json` / checkpoint / SID 导出 |
| 处置 | 失败后记录并关闭;未调参、未重跑、未改守卫(§19g 与 #672 第 3 条) |

## Stage3

按 #672 第 3 条,无有效 SID 时**不运行 Stage3**;本次未启动。

## 历史对照(不作为本次结果)

- #669 版本 `d5b48392f` 的尝试(`stage2_f92fedfc2c384e97968612d214533cd4`)同样在 epoch 49 触发守卫,当时为 `[1, 3, 4]`;`ec5d98333` 的 `[1, 3, 5]` 说明 #670/#671 修复未改变该塌缩形态。
- #668 的 `a230045e7` 两阶段数据(SID `14c4c127…`,collision 0.9985 waived,R@10 0.08356,R2 358)仅作历史实验,不能替代本次授权运行。

## 结论

授权版本在冻结 Stage2 配方下被候选自身的 SID 塌缩守卫中止,未产生有效 SID,因此没有 Stage3、没有 R2 新增归档;机制对齐判定仍为 ALIGNED(与训练失败分离)。日志:`results/stage2_RQ-VAE/_runs/stage2_fe77302aabb940f2942c847f2906f1c0/TIGER_2018_qinco3_rq/result/logs/train_migrated.log`。
