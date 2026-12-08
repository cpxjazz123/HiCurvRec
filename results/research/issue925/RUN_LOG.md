# Issue #925 RUN LOG

- issue body sha256: `f4406a1bd2a994e0abf1e2389e1ba688560486a1d4428cd2f7a236aeaa2ef2e6`
- INFRA_MODE: FROZEN(仅授权梯度累积 plumbing)
- 机制修改范围: `train_rqvae.py` accumulation plumbing + `tests/test_v35_accumulation.py`;
  核公式/`model/*.py`/目标构造不改。
- 锁定 SHA:`f300cdbc1b33`;plumbing diff 见 `ACCUMULATION_DIFF.diff`。
- 单卡实际:`world_size=1`,micro-batch 1024,accum 4,global 4096。

## 执行记录

(时间戳见下)
- `2026-12-08T18:53Z` Stage2 完成(c7e87bb2…);L1 collision 0.97500;**L1 守卫判 COLLAPSE**。
  该值与 v28(#901, L1 0.97521)几乎相同,且接近 256 码 / 9,922 商品的容量下限
  `1−256/9922=0.97420`;守卫阈值 0.5 会同时标记健康 v28。按 Issue 字面判定记录 COLLAPSE,
  不计入机制结果;继续 Stage3 仅作记录。
- `2026-12-08T18:58Z` Stage3 启动(记录用途);SID 准入 allow(L3 0.0333、quant 0.0991、rank 8.07 warning)。
- `2026-12-08T18:59Z` Stage3 训练开始(150 epochs,单卡,beam 20)。
- `2026-12-08T19:22Z` Stage3 完成:1,905 hits,R@10 0.0769013,rank_mismatches=0。
- `2026-12-08T19:25Z` Stage4 PASS(补 v35 `target_identity.json` 侧车后);R2 `447`(56 文件)。
