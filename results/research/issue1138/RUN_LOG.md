# Issue #1138 run log

| step | command / check | result |
|---|---|---|
| tree | copy `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq` | created v58 tree |
| target | `python3.9 results/research/issue1138/build_target.py` | PASS, 37.7 s |
| target tests | `pytest .../tests/test_formanorth.py -q` | 12 passed |
| full tree | `pytest .../tests -q` | 76 passed |
| model parity | `cmp` 4 files vs base | 4/4 identical |
| training | none | not run |

Target build output:

```text
gate PASS
rho 0.05125919896550236 raw -0.9669631706195203
moved 0.7699805068226121 tvar 0.0014321945450422092 r 13
rank 2 0.03313840155945419 0.2573099415204678
tri 0.15575870301868705 pairs 14
sha e49da2f50b9d4bedc6e6c042bc169f7c0bc3a5f3e2761ec74b7f35e11bf99f02
digest 6b9dea94000f896e7bddd1a436156a9786f2b949d17b130123dd001dc35f3f97
```
