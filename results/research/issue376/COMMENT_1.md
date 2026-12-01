## 冻结、实现与准入（issue #376）

- `FROZEN`；清单 `RUN_LOG.md`，诊断/六问 `DIAGNOSIS.md`，契约 `CONTRACT.md`；代码审查起点 `2c6a4900ee`。
- 全量稀疏支持：`P + 0.5 P²`，13,233,364 项（均值 1,335，最大 8,873），graph SHA `84282ee1...`，内容 digest `046dc1c8...`；构建脚本 `results/research/issue376/build_full_support.py`，只读训练划分。
- 支持覆盖（用 R2 159 的硬前缀复算）：至少两个同父支持的锚点 L2 9,845、L3 7,776（旧 top32 口径为 9,071/1,267；全量支持提高了覆盖）。
- 候选 `TIGER_2018_finehop_rq`：移除 beh 配对项和 #369 L1 项；每次辅助损失用公开硬量化得到 h1/h2（stop-grad），先按同父筛选全量支持再取 top32，L2/L3 各自的 `q=softmax(-d/0.2)` 与 `KL(p_graph‖p_hat)`，两层有效行等权，权重 0.20 + 原 ramp；父码本 stop-grad，辅助项不更新父码本。
- 测试：18 passed（仅 2 个冻结基线 `test_r48k_geometry` 遗留失败）；模块梯度 `MODULE_CHECKS.json` PASS：encoder 8 参数、L2/L3 码本非零，L1 码本梯度 0；机制激活 2-epoch 真实入口 smoke：`finehop_loss 0.9487/0.9768`，valid L2 1,953/1,936、L3 231/283，collision 0.0347。
- `checks.run_all` PASS（1 epoch，collision 0.0373）。

派发 Stage2 唯一候选（1000 epochs、seed 42、四卡）。
