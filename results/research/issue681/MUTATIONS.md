# Issue #681 mutation evidence

`results/research/issue681/mutations.py` copies the candidate tree to a
repository-local scratch tree, applies each mutation once, and runs
`tests/test_geodesic.py`.

| mutation | detected |
|---|---|
| sphere dot-product sign | yes |
| hyperbolic dot-product sign | yes |
| sphere log uses asin instead of acos | yes |
| hyperbolic log drops acos/cosh clamp | yes |
| c=0 branch stops matching frozen baseline | yes |

Result: **5/5 detected**.
