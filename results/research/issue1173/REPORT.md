# Issue #1173 - CLCS hypothesis and prototype gate revision

## Fixed

1. **Right-singular convention unified.**
   - `CONTRACT.md` and `v63_operator.py` use `Vt[0]` (top right singular
     vector), not the left singular vector.
   - Degenerate top singular values (`sigma_1 - sigma_2 <= 1e-12`), singleton,
     and rank-deficient cells are no-ops. Sign uses the largest-|.| coordinate;
     ties use the smallest index. Projection ties use item id ascending.
2. **Spectral bound and Chebyshev accuracy.**
   - On the canonical reciprocal-forward graph:
     `lambda_max(L(0)) = 1.9999999999999987`,
     `lambda_max(L(kappa)) = 1.999999999999998`; the certified scale is `lamU=2.0`; the test also checks `lamk <= lam0 + 1e-10` and real `T63` movement (`72` rows, rel_norm `0.06066315648260001`).
   - Both heat-kernel calls use `lambda_max_upper = max(lam0, lamk)` with
     `lamk <= lamU + 1e-10` and `lamU <= 2 + 1e-10`.
   - Dense `scipy.linalg.expm` accuracy on the largest component of a small
     connected fixture is `<= 1e-10`; the real graph uses
     `scipy.sparse.linalg.expm_multiply` because its largest component has
     9,913 nodes (a dense 9,913² `expm` is infeasible).
3. **Prototype tests.**
   - End-to-end `T_kappa -> T63 -> four-code SID` zero-flow for `eta=0`,
     all `kappa=0`, and all `kappa=c`.
   - Whole-row multiset assertions per `(L1,L2)` cell.
   - Exact `F`/`F_orth` truth table on dyad, triangle, 4-cycle, K4, star, P4,
     K2,3, K3,3, plus a mixed nonzero table.
   - Real reciprocal graph preflight: `1,580` moved rows,
     Pearson `0.0519684904`, Spearman `0.0512591990` (`<= 0.3`).
4. **Causal/toolchain closure.**
   - v62 `155` target rows vs `5,586` L3 SID changes and `17.51%` Stage3
     target events is documented in `V63_HYPOTHESIS.md`/`DIAGNOSIS.md`.
   - `TOOL_CHAINS.json` records Stage3 trainer/beam/final-test/checkpoint/SID
     paths and the `logs/pytest_v63.log` SHA.

## Evidence

- `results/research/issue1173/REAL_GRAPH_PREFLIGHT.json`
- `results/research/issue1173/GATE_CHECK.json`
- `results/research/issue1172/V63_HYPOTHESIS.md`
- `results/research/issue1172/CONTRACT.md`
- `results/research/issue1172/v63_operator.py`
- `results/research/issue1172/tests/test_v63_operator.py`
- `results/research/issue1172/pytest_v63.txt` (`11 passed`, exit 0)
- `results/research/issue1171/TOOL_CHAINS.json`

## Boundary

No Stage2, SID export, Stage3, Stage4, R2, training, rerun, tuning, threshold
scan, Stage3 rerank or inference postprocess. v62 remains frozen. The revised
v63 gate passes for a **written hypothesis only**; no run is authorized here.
