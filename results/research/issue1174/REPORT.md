# Issue #1174 - v63 spectral/ordering/test-receipt repair

## Fixed

1. **Spectrum / T63 movement**
   - `v63_operator.py` now uses the independent certified normalized-Laplacian
     bound `lamU=2.0`; it no longer uses the tautological
     `max(lam0, lamk)` comparison.
   - The real reciprocal graph independently satisfies
     `lam0=1.9999999999999987`,
     `lamk=1.999999999999998`,
     `lamk <= lam0 + 1e-10`.
   - Tests now measure the real `T63` movement: `72` rows,
     `rel_norm=0.06066315648260001`; plus sign-flip, degenerate, singleton,
     rank-deficient, and equal-projection-by-item-id cases.
2. **CONTRACT ordering quantity**
   - `CONTRACT.md` now orders rows by `b_i=<T_kappa_i,u_p>`, matching
     `V63_HYPOTHESIS.md` and `v63_operator.py`; the target head is not used for
     ordering.
3. **Test receipts / tool-chain paths**
   - `logs/pytest_v63.log` and `pytest_v63.txt` are both the current
     `11 passed in 6.15s` run, SHA
     `0409e4ff5639198583a3c943d0f78eaa7c06109ffc3994ba304dbc4c24073cc3`.
   - `TOOL_CHAINS.json` records both the original Stage3
     `.../test_final.json` path and `results/research/issue1170/test_final.json`;
     both have SHA `0c03e3ab...`.
   - `STATUS.json`, `REPORT.md`, `V63_GATE.json`, and both close comments use
     `11 passed`; no stale 4/7/8 value remains.

## Evidence

- `results/research/issue1172/v63_operator.py`
- `results/research/issue1172/tests/test_v63_operator.py`
- `results/research/issue1172/CONTRACT.md`
- `results/research/issue1172/pytest_v63.txt`
- `results/research/issue1173/REAL_GRAPH_PREFLIGHT.json`
- `results/research/issue1174/RECEIPT_RECONCILIATION.json`
- `results/research/issue1171/TOOL_CHAINS.json`

## Boundary

FROZEN; no Stage2, SID export, Stage3, Stage4, R2, training, rerun, tuning,
Stage3 rerank, or inference postprocess. v62 remains frozen. This repair
authorizes no v63 run.
