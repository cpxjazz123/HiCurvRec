# Issue #840 RUN_LOG

- issue #840(body sha256 `a6ddfe68…`);锁定 SHA `a628e57d0d`;INFRA_MODE FROZEN;树零 diff。
- 计划:Stage2 → C3 gate → Stage3(in-test trace)→ Stage4 → R2 → 配对报告 → 关闭。

## Stage2 (done)

- run `stage2_1b0ea505654247c9a775cc3b706c3112`; smoke PASS; 4-rank DDP, per-rank 1024, global 4096, 1000/1000, exit 0.
- SID `2dde0aa605a1d447337a8f0fbc965419593035be75cd113a5b2b9a53a8132b2f`.
- metrics: `l1_hard_er 13.2553`, collisions `0.975610/0.429752/0.079016`, occupancy `[242,256,256]`, P/N `0.091313/0.006889`, C `2.24832`, kernel drift **0.0**.
- C3 gate allow=true, **no warnings** (quant 0.0594, rank 4.184); binding `5ce90947…`; layer record `2a3f0699…`.
