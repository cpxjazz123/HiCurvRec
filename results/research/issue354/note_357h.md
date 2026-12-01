两处复核修复已落地并测试通过（commit 0516f58e）：
① 逐轮刷新分簇：`step(raw_module, weight, epoch)` 在 epoch 入口用当前码本重聚类（`_labels_epoch` 追踪），trainer 传入 epoch；测试 `test_labels_refresh_at_epoch_entry` 证明码本变化后标签刷新。
② 协同对齐路径：`self.proj` 换成固定的 seed 42 正交投影（32→64，`requires_grad=False`，不进 optimizer），co-alignment 的梯度经 q 到达编码器/码本；旧 Linear 从未被 optimizer step/zero_grad 的问题消除。
现有 R2 161（0.0822）按复核意见保留，不重复运行同一实现。
