# Issue #1177 check

| acceptance item | result |
|---|---|
| candidate tree copied and ARM_NAME changed | pass |
| `model/*.py` base-identical | pass (copied unchanged) |
| 8-graph `F_orth` truth table / dense `expm <=1e-10` / overflow raises | pass |
| real graph `T_kappa=1580`, `T63=72`, `rel_norm=0.060663...`, degree confound <=0.3 | pass |
| per-cell complete row multiset | pass |
| right-SVD sign/degenerate/singleton/rank-deficient/tie | pass |
| `export_check.py` v63 adapter discovery | pass |
| plain `get_indices` rejection | pass (adapter test) |
| G1 double columns 0/9922 | pass (`g1_check(sid,sid)`) |
| 9,922 unique four-code SID | pass |
| `eta=0` / all kappa=0 / all kappa=c zero flow -> 4-code SID | pass |
| `MODULE_CHECKS`/source SHA | recomputed |
| full candidate suite | `85 passed`, exit 0 (`pytest_full.txt`) |
| training | none |
