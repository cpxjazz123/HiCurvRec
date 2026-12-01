论文式 (4) 已按规格落地：`letter2.py` 用容量约束 k-means 对每层码本聚类（尺寸界取 `vq.py::constrained_km`；确定性最远点初始化，`k_means_constrained` 不可用），按当前选中码字查簇、以 seed 42 从同簇抽另一码字作正例（从不等于自身），量化向量对全码本点积为 logits、屏蔽自身码字、对同簇正例做 cross entropy；梯度覆盖编码器、码本与投影。
测试：聚类确定性/容量、自屏蔽/同簇采样/参考 CE 一致、真实训练步的编码器+码本+投影梯度，全部通过。
冻结协议 Stage3：test_R@10 = 0.0822（R@5 0.0662）；`decode_trace.npz` 由本次 test 直接产出（rows 24772、r10 与 test_final 一致、rank_mismatches 0），R2 161 VERIFY_OK。该结果低于冻结基线 0.0845，作为机制真实现的诊断结论记录。
