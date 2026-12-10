Issue #1040 **closed — recip NEGATIVE, early stop executed.**

- Lock verified `9d13c79cca`; target SHA matches; `calk.py` and `model/*.py` unchanged.
- Stage2 recip single card: `stage2_1f57bfb4…`, 1000 epochs 144 s, gate PASSED, micro 1024 × accumulation 4 = **global 4096**; SID `c59f8d68…`, L3 collision 0.0545, `l1_hard_er=19.0853`, L2 prefixes 6,259.
- SID admission `allow=true` (collision 0.0545, quant 0.0720, rank 6.777).
- Stage3 formal: generation `Dec-11-2026_07-06-12`, 150 epochs, gate PASSED, ckpt `29f1517c…`; full test_final + predictions + in-test trace (24,772 rows, `rank_mismatches=0`).
- Result: `test_recall@10=0.0832391` → **2,062 hits** vs baseline **2,136** and S_single **2,166**; paired 575 gained / 649 lost → **-74**.
- Layer trace: L1/L2/L3 survival 11,111/3,613/2,749; L2|L1 0.3252, L3|L2 0.7609; `er=19.0853`.
- CALK beats U1b on recip (1,745 → 2,062) but not Phase 1; no m4/wedge/ffl/m3 runs.
- No Stage4/R2/replay/multi-seed. Evidence: `results/research/issue1040/{REPORT.md,EVIDENCE.json,recip_trace_stats.json}`; commit follows.
- Per protocol, CALK is frozen; a new first-segment mechanism issue is required.
