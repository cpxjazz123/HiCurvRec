Issue #1044 **closed — recip NEGATIVE, early stop executed.**

- Lock verified `88bafb6df0`; `trcbt.py` `67d1b312…`; target SHA matches; TR-CBT orth Procrustes 0.14985 / raw delta 0.15000, alpha 0.99356.
- Stage2 recip single card: `stage2_bbea4a65…`, 1000 epochs, gate PASSED, micro 1024 × accumulation 4 = **global 4096**; SID `e18e72cf…`, L3 collision 0.0483, `l1_hard_er=19.1129`.
- SID admission `allow=true` (collision 0.0483, quant 0.0661, rank 5.586).
- Stage3 formal: generation `Dec-11-2026_08-59-19`, 150 epochs, gate PASSED, ckpt `cae84ee9…`; full test_final + predictions + in-test trace (24,772 rows, `rank_mismatches=0`).
- Result: `test_recall@10=0.0792427` → **1,963 hits** vs baseline **2,136** and S_single **2,166**; paired 566 gained / 739 lost → **-173**.
- Layer trace: L1/L2/L3 survival 10,629/3,322/2,565; L2|L1 0.3125, L3|L2 0.7721; `er=19.1129`.
- No m4/wedge/ffl/m3 runs. No Stage4/R2/replay/multi-seed.
- Evidence: `results/research/issue1044/{REPORT.md,EVIDENCE.json,recip_trace_stats.json}`; commit follows.
- Per protocol U3/U3b is frozen; a new first-segment mechanism issue is required.
