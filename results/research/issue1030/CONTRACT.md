# Issue #1030 contract (Phase 5 first segment, no training)

Hypothesis: the recip failure is driven by its near-degenerate spectrum; protect
the near-degenerate subspace and apply the v23 kernel only to separated directions.

Mechanism per candidate (5 motifs, no motif branch):
1. `T0` = Phase 1 frozen target.
2. `Tk` = calibrated v23 target (gain from Phase 3; #1027 fallback rows).
3. SVD of `T0`; merge consecutive singular values while
   `|s_i - s_{i+1}| / s_i < 0.01` (`REL_GAP_TOL`, fixed prior).
4. `P_deg` = span of groups with size > 1; `T_new = P_deg T0 + (I−P_deg) Tk`.
5. `g=0` returns the frozen Phase 1 arrays and `content_digest` bitwise.
6. `valid` equals Phase 1; `Tk` undefined rows use the Phase 1 value (residual 0),
   recorded as `tk_native_valid`/`fallback_rows`.
7. No motif branch, dual kernel, graph curvature or curriculum; `model/*.py` zero diff.

Acceptance: five candidates; `g=0` bitwise; calibrated gain; fixed 0.01 tolerance;
complete degenerate diagnostics (recip near 28); tests/DDP/CUDA/guard; no training,
no Stage2/SID/Stage3/Stage4.

INFRA_MODE: FROZEN.
