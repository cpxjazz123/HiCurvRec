# Issue #922 RUN LOG

- issue body sha256: `e730c8ec2016046f5ed90586323f0a2e2e61b2b13f16d93378c202e3f8da3cc3`
- INFRA_MODE: FROZEN(仅授权梯度累积 plumbing)
- 机制修改范围: `train_rqvae.py` 的 accumulation plumbing + `tests/test_v33_accumulation.py`;
  核公式/`model/*.py`/目标构造不改。
- 锁定 SHA:`c1cb2bb74022`;plumbing diff 见 `ACCUMULATION_DIFF.diff`。
- 单卡实际:`world_size=1`,micro-batch 1024,accum 4,global 4096。

## 执行记录

- `2026-12-08T17:42Z` 累积 plumbing 测试 3 passed;全量 58 passed。
- `2026-12-08T17:43Z` `stage2_start` 派发 `stage2_8ae879d80df245cc8005b8c305da05e8`;smoke + 准入通过。
- `2026-12-08T17:46Z` Stage2 训练结束:1000 epochs,188.1 s;SID 导出。
- `2026-12-08T17:47Z` Stage2 metrics 记录(§63);SID sha `2f38b01a…`。
- `2026-12-08T17:47Z` `stage3_start` 启动;export gate allow;collision 0.0379;quant 0.0918;effective rank 8.15 warning。
- `2026-12-08T17:47Z` layer record 初次因 SID 路径写为相对路径被诊断拒绝;在任何 Stage3 分数产生前用绝对路径+run_id 重写。
- `2026-12-08T17:47Z` 记录 receipt `world_size` 缺陷(D1)。
- `2026-12-08T17:51Z` Stage3 单卡训练开始(150 epochs,beam 20,同轮 trace)。
- `2026-12-08T18:18Z` Stage4 首审 FAIL:`stage2_target_identity`。原因:树内缺 `target_identity.json` 侧车,
  Stage4 回退解析 `graphcoord.py` 的旧 issue501 声明,与 v33 metrics 的 graph_target 不一致。
  新增侧车(只声明已冻结的 v33 target,不改机制/模型/目标),重跑 Stage4。
