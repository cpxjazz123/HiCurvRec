# Issue #1035 verdict

**PASS for the first-segment scope.**

- Five candidates, `model/*.py` zero diff, shared byte-identical `canp.py`
  (`586e355b…`), shared constants `C0=1.0, gamma=0.35, Z=2.5, EPS=1e-12`.
- Zero curvature and `gamma=0` are bitwise equal to the Phase 1 builder.
- Potentials are positive and bounded; adjacency is zero-diagonal, exactly
  symmetric, strictly positive; gradcheck non-zero; constant potentials preserve
  the normalised operator.
- Target-level diagnostics show **all five candidates non-degenerate**
  (Procrustes 0.0387–0.3825; unique potentials 1,952–9,819), with no NaN/Inf.
- Tests 48/43/43/45/42 pass; DDP gloo 4-rank and CUDA smoke pass.
- No training, no Stage2/SID/Stage3/Stage4, no replay.

Known caveat recorded: applying the potential to the raw input graph instead of
the motif operator is a no-op on m3/wedge/m4; the delivered placement is the one
that satisfies both constant-potential invariance and non-degenerate targets.
