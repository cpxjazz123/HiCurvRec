# #413 LETTER（干净 base_rq 派生）严格协议结果：复现成功

- 候选：`TIGER_2018_letter5_rq`，仅 `letter2.py` 新增 + `train_rqvae.py` 修改（逐文件 diff 已登记 `letter5_baseline_diff.json`），无 beh_rq 商品对/行为损失。
- 机制：协同对齐（固定 seed 投影、collab 哈希绑定）+ 约束码本聚类/同簇对比（作者 KMeansConstrained 求解器、逐 epoch 重聚类、ramp 0→0.2）；测试 4 例通过（对账、容量、自掩码、逐轮刷新）。
- Stage2（1000 epoch/seed 42，`stage2_d97874cd`）：SID 碰撞 **0.0787**（闸门 ALLOW），§63 已记（`aa375e75…`）。
- Stage3（基线训练器 `a0780aa6`、单卡 batch 4096、infer 512、150 epoch、seed 42、beam 20，生成 `Dec-02-2026_00-58-47`）：
  **test_R@10 = 0.1023**（R@5 0.0841），高于 8.45% 基线（0.0845）与 0.065 采纳线。
- 双条件：机制核验通过 ✓ + 原始 Recall@10 > 0.0845 ✓ → **复现成功**（首组）。
- 归档：离线重放 `decode_trace.npz`（零改写的只读重放），R2 编号见台账。
