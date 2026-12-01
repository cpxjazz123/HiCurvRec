## Stage2 负结果与 Stage3 缺口（issue #376）

Stage2 run `stage2_b5142f27589242988f583ae2c6a1bffb` 完成 1000 epochs（seed 42、四卡）：

- 三码碰撞 **0.847410**（硬闸门 <0.40 未通过）；码本占用 L1/L2/L3 **16 / 69 / 87**；distinct L2 242、L3 1,514；L1 Hard ER 1.6562。
- SID sha256 `8bcd97d161372d79dab9dea3545eeb9578034816ef5844938f723e7e0c8d6dff`；分层记录 `results/stage2_RQ-VAE/TIGER_2018_finehop_rq/stage2_metrics/8bcd97d1....json`。
- 机制本身已通过实现验收：同父筛选先于 top32、L2/L3 独立梯度、父码本零梯度、aux-off 公共路径不变；全量支持覆盖 L2 9,845 / L3 7,776 个锚点（`results/research/issue376/`）。
- 失败形态：细层 KL 的梯度把三层码本压到极少数码（H376-4 支持）；L3 有效行在 smoke 中仅 231/2,048，监督过稀且过强。
- 按 §19g 不调参、不换种子、不使用 `waive_collision`。SID 过不了 §89 硬闸门，因此 Stage3 未运行，无 `test_R@10`；该缺口已写入 `VERDICT.md`，不归档 R2。

结论：以“实现完成 + Stage2 硬闸门负结果”关闭 #376。
