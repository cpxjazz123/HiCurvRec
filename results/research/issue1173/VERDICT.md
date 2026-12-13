# Issue #1173 verdict

**REVISION COMPLETE; GATE PASS FOR WRITTEN HYPOTHESIS ONLY; NO TRAINING.**

All four audit groups are addressed:

1. Right singular vector is now `Vt[0]`, with explicit sign, tie, singleton,
   rank-deficient, and degenerate-top no-op rules.
2. Chebyshev scaling uses the certified `max(lam0, lamk)` upper bound; the
   reciprocal graph values are `1.9999999999999987 / 1.999999999999998`, and the
   dense fixture / sparse real-graph checks pass at `<=1e-10`.
3. The prototype now has eight passing tests covering end-to-end zero flow,
   whole-row multiset, the exact small-graph `F_orth` truth table, and the real
   reciprocal graph preflight.
4. The v62 `155 -> 5,586 -> 17.51%` causal account is documented; Stage3 paths
   and the pytest log SHA are recorded in `TOOL_CHAINS.json`.

No Stage2, SID export, Stage3, Stage4, R2, training, rerun, tuning, threshold
scan, Stage3 rerank or postprocess was run. v62 remains frozen. This verdict
authorizes only the next mechanism-implementation issue, not a training run.
