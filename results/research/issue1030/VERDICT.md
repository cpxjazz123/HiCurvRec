# Issue #1030 verdict

PASS for the first-segment scope.

- Five candidates with `g=0` bitwise equal to Phase 1 (5/5), calibrated v23 gain,
  fixed `REL_GAP_TOL=0.01`, no motif branch.
- recip degenerate dimension = 30 (expected "near 28"), energy 92.3%, separated 2;
  recorded with the grouping `2,4,22,2`.
- ffl 549 / m4 1 Tk-undefined rows use the Phase 1 fallback and are finite/tested.
- Tests 51/53/56/71/51 pass; DDP gloo 4-rank, CUDA, capacity guards pass;
  `model/*.py` zero diff.
- No training; no Stage2/SID/Stage3/Stage4.
