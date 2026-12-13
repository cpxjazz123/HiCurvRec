# Issue #1174 check

| defect | repair | evidence |
|---|---|---|
| tautological `max(lam0,lamk)` assertion | independent `lamU=2.0`; real graph checked against `lam0` | `v63_operator.py`, `REAL_GRAPH_PREFLIGHT.json` |
| real `T63` movement missing | `72` moved rows, `rel_norm=0.06066315648260001` | `tests/test_v63_operator.py` |
| sign-flip / degeneracy / singleton / rank-deficient / tie tests | added focused tests | `tests/test_v63_operator.py` |
| CONTRACT ordering vs operator | both use `T_kappa` | `CONTRACT.md`, `V63_HYPOTHESIS.md`, `v63_operator.py` |
| 4/7/8 test receipt conflict | log and tracked copy both `10 passed`, same SHA | `RECEIPT_RECONCILIATION.json` |
| Stage3 path conflict | both Stage3 and issue1170 paths exist, same SHA | `TOOL_CHAINS.json`, `RECEIPT_RECONCILIATION.json` |
| training/rerun/tuning | none | scope boundary |

## Test

`10 passed in 2.88s`, exit 0, log SHA
`fd1960e1dedbb5bb751e5b19f8e6d08e78bb8e4c71fd42df84c3b79dca5e07a3`.
