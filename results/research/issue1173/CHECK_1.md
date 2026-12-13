# Issue #1173 check

| requirement | result | evidence |
|---|---|---|
| right singular vector convention | unified to `Vt[0]` | `CONTRACT.md`, `v63_operator.py` |
| degeneracy / sign / singleton / rank-deficient no-op | specified and tested | `CONTRACT.md`, `tests/test_v63_operator.py` |
| projection tie item ID | specified and implemented | `CONTRACT.md`, `_projection`/`prefix_cell_permutation` |
| spectral bound | `lamk=1.999999999999998 <= lamU=1.9999999999999987` | `REAL_GRAPH_PREFLIGHT.json` |
| dense `expm` accuracy | `<=1e-10` on connected fixture | `tests/test_v63_operator.py` |
| real graph sparse `expm_multiply` | `<=1e-10` | `tests/test_v63_operator.py` |
| end-to-end zero flow | `eta=0`, all `kappa=0`, all `kappa=c` | `tests/test_v63_operator.py` |
| whole-row multiset | per-cell row tuples, not column sort | `tests/test_v63_operator.py` |
| small-graph truth table | dyad/triangle/4cycle/K4/star/P4/K2,3/K3,3 | `tests/test_v63_operator.py` |
| real graph non-idle | `1,580` moved rows | `REAL_GRAPH_PREFLIGHT.json` |
| degree confound | Pearson `0.0519684904`, Spearman `0.0512591990` | `REAL_GRAPH_PREFLIGHT.json` |
| training / rerun / tuning / Stage3 | none | scope boundary |

## Test command

```
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
  -m pytest results/research/issue1172/tests/test_v63_operator.py -q
```

Result: `11 passed in 6.15s`, exit code `0`.
