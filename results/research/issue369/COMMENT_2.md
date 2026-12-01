## 机制实现与准入（issue #369）

- 候选树 `stage2_RQ-VAE/TIGER_2018_hop2diff_rq` 从冻结 `baseline/TIGER_2018_beh_rq` 复制，仅改 `ARM_NAME`、新机制、调用点与测试；`model/` 逐字节未动。
- 冻结图复算与 issue 完全一致：115,364 边、9,913 非孤立商品、9 孤立、总权重 131,837、图 SHA `84282ee1...`；train SHA `813b24b...`。
- 目标表：9,913 锚点 × top-32，行和 ∈ [1−1.2e−7, 1+2.4e−7]；内容摘要 `396e658b...`；哈希校验失败即拒绝加载。
- 测试：`pytest tests` 37 passed；仅剩 2 个与机制无关的基线遗留失败（`test_r48k_geometry` 引用已不存在的 `TIGER_mixed_rq` 路径 / 旧 kappa 常数），在冻结 `baseline/TIGER_2018_beh_rq` 上逐字同样失败。
- 变异测试 7/7 被指定断言抓到（`tests/MUTATIONS.md`）。
- 分模块验证：`MODULE_CHECKS.json` PASS——encoder 8 个参数与第一层码本收到非零有限梯度，第二/三层码本梯度为 0；`weight=0` 时公共前向逐项不变。
- 真实入口：`checks.run_all` PASS（1 epoch，collision 0.0384）；机制激活的 2-epoch 真实入口 smoke 输出 `twohop_kl=0.3706/0.3782`、valid rows 2048、collision 0.0341。
- Infra 摘要保持 `9ca841ce...`（未改公共组件）。

派发 Stage2 唯一候选（1000 epochs、seed 42、四卡）。
