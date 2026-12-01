原版容量约束聚类已按作者实现落地并完成冻结协议评估：
- `letter2.py` 逐步骤移植 `RQ-VAE/trainer.py::constrained_km`：10 次 k-means++ 初始化（RandomState(42)）、容量约束最小费用流分配（SimpleMinCostFlow 图与 `k_means_constrained` 一致）、size_min=min(N//(2k),10)/size_max=6k、max_iter=10、n_init=10、tol=1e-4，按 inertia 选最优。
- 对账：在 3 个固定 256 码本 fixture 上与 k-means-constrained 0.7.3（numpy 1.26 参考环境）**标签逐位一致**（fixtures/letter_reference_labels.json）。
- 同簇正例非自身、无跨簇回退；协同对齐走固定 seed 42 正交投影（无梯度）；逐 epoch 以当前码本重聚类。
- Stage2（`stage2_cc2f4cca`，1000 epoch/seed 42）有效 SID 0.0536（§63 已记），Stage3 test_R@10 = **0.0819**（R@5 0.0677），内建轨迹 24,772 行 0 失配，R2 165 VERIFY_OK。
- 复现成功判据（>8.45%）未达成：**0.0819 < 0.0845，记为负结果**；机制验证（对账、梯度、逐轮刷新、SID/checkpoint）全部通过。
