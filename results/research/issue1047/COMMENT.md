Issue #1047 **closed — recip NEGATIVE, early stop executed.**

- Lock `9c0ac3d0c6`; `caci.py` `21a57c2c…`; target SHA unchanged. CACI gate on train_ids: L1 distance-change share 0.9925 (label-invariant), index change 0.9938 (label-sensitive), Chamfer 0.00486, max displacement 0.31 — PASS.
- Stage2 recip single card: `stage2_76cbac2d…`, 1000 epochs, gate PASSED, micro 1024 × accumulation 4 = **global 4096**; SID `2f21c04e…`, L3 collision 0.0466, `l1_hard_er=19.1473`, L2 prefixes 6,251.
- SID admission `allow=true` (collision 0.0466, quant 0.0652, rank 5.483).
- Stage3 formal: generation `Dec-11-2026_10-38-10`, 150 epochs, gate PASSED, ckpt `40555ccb…`; full test_final + predictions + in-test trace (24,772 rows, `rank_mismatches=0`).
- Result: `test_recall@10=0.0775472` → **1,921 hits** vs baseline **2,136** and S_single **2,166**; paired 536 gained / 751 lost → **-215**.
- Layer trace: L1/L2/L3 survival 10,307/3,288/2,532; L2|L1 0.3190, L3|L2 0.7701; `er=19.1473`.
- No m4/wedge/ffl/m3 runs. No Stage4/R2/replay/multi-seed.
- Evidence: `results/research/issue1047/{REPORT.md,EVIDENCE.json,recip_trace_stats.json,caci_gate.json}`; commit follows.
- Per protocol CACI is frozen; a new first-segment mechanism issue is required.
