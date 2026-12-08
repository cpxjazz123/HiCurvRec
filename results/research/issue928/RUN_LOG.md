# Issue #928 RUN LOG

- issue body sha256: `306dff1bf764ddd9044c2a055d376e1211507b164cb5aa6df0fcaaae95a75b32`
- INFRA_MODE: FROZEN(仅授权梯度累积 plumbing)
- 机制修改范围: `train_rqvae.py` accumulation plumbing + `tests/test_v28_m4_accumulation.py`;
  其余不改。
- 锁定候选:`0f5fd134d3`;守卫:`f23e049ca390`。
- 单卡实际:`world_size=1`,micro-batch 1024,accum 4,global 4096。

## 执行记录

(时间戳见下)
- `2026-12-08T19:56Z` Stage2 完成(run `stage2_27f7be7865c343f4bcc3ca7acb4c777f`),1000 epochs,
  SID `4a9fe8ba…`;L1 collision 0.974904,unique 249,`L1_norm=0.02734` → 守卫 **OK**。
- `2026-12-08T20:03Z` Stage3 完成:1,824 hits,R@10 0.0736315,rank_mismatches=0。
- `2026-12-08T20:19Z` Stage4 PASS;R2 `448`(58 文件)。
