## 根因修复（owner 选 A / BUILD）

Owner 通过选项 A 授权修复 trace producer。进一步诊断发现真正的根因不在 beam 实现：

- `stage3_T5Train/train_HG-Rec.py` 的 `best_checkpoint` 只在 rank 0 的保存分支里赋值；
  rank 1–3 保持 `None`，测试时**不加载 best checkpoint**，用 final-epoch 权重评估。
- 因此原 generation 的 `test_R@10 = 0.079041` 是 **混合权重**结果：rank0 行来自 best checkpoint
  （epoch 142），rank1–3 行来自 epoch 150；这也解释了为什么 rank0 回放 0 mismatch、
  rank1–3 分别 254/243/227 mismatch。用 trainer 自带 `evaluate` 在 rank1 上也复现 254 mismatch。
- 结论：该 generation 的逐样本预测不可复现、不能作为正式结果归档。

修复（BUILD，仅限 owner 授权范围）：

1. `resolve_test_checkpoint()`：所有 rank 在测试前解析同一个 `HG_Rec_best.pth`，并在 DDP 下先
   `dist.barrier()`，确保 rank0 的保存对所有 rank 可见。
2. `decode_trace.py` 的 replay 使用 generation 自己的 `infer_size`（本 run 1024），不再硬编码 512。
3. in-test recorder 的失败改为捕获 `BaseException` 并记录 warning，不再让 rank0 静默退出。

回归测试：`results/research/issue369/test_infra_fix.py`。

由于原 generation 的 rank1–3 权重已丢失，必须用修复后的 trainer 重跑同一 Stage2 SID 的 Stage3
（同 150 epochs/seed 42/beam 20，不改协议；这是修 bug，不是调参），并以新 generation 作为正式结果。
