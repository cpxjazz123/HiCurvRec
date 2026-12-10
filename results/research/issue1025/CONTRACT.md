# Issue #1025 contract (Phase 4 first segment, no training)

Hypothesis: keep the Phase 1 dominant subspace (top-k, k=8) and apply the v23
kernel only to the residual/tail.

Mechanism per candidate (5 motifs, no motif branch):
1. `T0` = Phase 1 frozen target (same lineage loader).
2. `Tk` = same target with the v23 kernel (`gain > 0`), built read-only from the
   Phase 3 modules.
3. SVD of `T0`, keep `P_top` = top-8 left singular vectors.
4. `T_new = P_top T0 + (I − P_top) Tk`.
5. `g=0` returns the frozen Phase 1 arrays and `content_digest` bitwise.
6. `g>0` yields `T_new` with the Phase 1 valid mask; finite.
7. No motif branch, no dual kernel, no curriculum (`beh`), `model/*.py` zero diff.

Acceptance:
1. Five candidates copied from Phase 1 baselines; `model/*.py` zero diff.
2. `g=0` bitwise equal to Phase 1 including `content_digest`.
3. Fixed k=8, no motif branch; complete target diagnostics.
4. Zero-curvature/positive/finite, gradcheck, zero-weight, same-degree topology,
   5+ mutations, CPU gloo DDP 4-rank, single-card CUDA, capacity guard.
5. No training, Stage2/SID/Stage3/Stage4.
6. No files copied from closed v23 candidates (their formula is read-only reference).

INFRA_MODE: FROZEN. Only candidate-local mechanism code and tests may change.
