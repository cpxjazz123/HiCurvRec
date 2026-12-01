# #408 基线 Stage3 协议重跑：完成

- 复用 Stage2 `stage2_4aedc91f` 的 SID（碰撞 0.0805，SHA `b4fde80c…`），仅重跑 Stage3。
- 训练器：基线版 `a0780aa6…`（提交 `0622399…`）；启动日志：`mode=single-gpu world_size=1 train_batch=4096 global_train_batch=4096 infer_batch=512`；150 epoch、seed 42、beam 20、同一数据/映射。
- **test_R@10 = 0.0826**（R@5 0.0682），生成 `Dec-02-2026_00-03-05`；离线重放 `decode_trace.npz`（24,772 行，0 失配），R2 181 VERIFY_OK（该编号现指向严格协议 run；batch-1024 的 0.0645 仅保留在 #405 记录中）。
- 结论：batch 之前的 1024 是 0.0645 差异的主因；严格同协议下 HG-Rec 为 **0.0826**，与基线 0.0845 差 0.0019，仍低于 8.45%，#354 双条件不满足。关闭本 Issue，负结果归档。
