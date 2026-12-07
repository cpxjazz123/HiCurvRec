# Issue #838 RUN_LOG

- issue #838(body sha256 `f87852af…`);锁定 SHA `00999f2ac4`;INFRA_MODE FROZEN;树零 diff。
- 计划:Stage2 → C3 gate → Stage3(in-test trace)→ Stage4 → R2 → 配对报告 → 关闭。

## Stage2 (done)

- run `stage2_db182edcbaf04b9c8501e2b0afa55601`; smoke PASS; 4-rank DDP, per-rank 1024, global 4096, 1000/1000, exit 0.
- SID `5a8bfd798e871dde3fe73453f8ce2847bd9706bd03010f18fbc3b9d872af491f`.
- metrics: `l1_hard_er 13.5795`, collisions `0.975811/0.438218/0.077706`, occupancy `[240,255,256]`, P/N `0.096884/0.007135`, C `2.30744`, kernel drift **0.0**.
- C3 gate allow=true, **no warnings** (quant 0.0593 in band, rank 4.215 < 8); binding `35a98f92…`; layer record `1a75eafb…`.
