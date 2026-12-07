# Issue #857 VERDICT — PAPER_PACKAGE_V23 delivered

**C1, C2, C3 satisfied. No training; no candidate/model/tools/Stage3/assets edits.**

- MAIN_TABLES.md/json: complete five-motif comparison — frozen Euclidean baselines (three-seed
  details + means for m3/recip/ffl), Stage-1 references, best historical single-kernel arms,
  final v23 hits/R@10/R@5/NDCG@10/@5, deltas and 24,772-row win/loss, first-loss
  L1/L2/L3/full, L2|L1, L3|L2, Stage2 l1_hard_er, collisions, occupancy, P/N/C, base_rq 2,093,
  R2 163 2,550, R2 123 2,566.
- FORMULA_AND_REFUTATIONS.md: the shared v23 operator, per-motif calibration (c, gain, alpha,
  gate, w, effective weights) and the full #830/#834/#839/#849/#853 refutation matrix.
- REPRODUCIBILITY_MANIFEST.json: arm dirs, Git/target/SID/checkpoint SHAs, Stage4 audit files and
  R2 paths; **all paths present and every target/SID hash matches at the recorded HEAD**.
- Read-only acceptance test passes.
