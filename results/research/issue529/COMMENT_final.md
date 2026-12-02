# Issue #529 closed — GeoSplitRQ solved the 4th code by collapsing L1 to 3 codes

## Final run (single frozen protocol, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_geosplit`** | **2,009** | — | — |
| `graphm3` | 2,468 | **−459** | −1.853 |
| #528 `graphm3_geoalign` | 2,218 | −209 | −0.844 |
| `base_rq` | 2,093 | −84 | −0.339 |
| R2 163 / R2 123 | 2,550 / 2,566 | −541 / −557 | −2.184 / −2.249 |

`test_R@10 = 0.0810996286129501`; `test_R@5 = 0.0658808331987728`.

## Layer decomposition
| stage | graphm3 | #528 | GeoSplitRQ |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 13,957 | **24,772 (trivial)** |
| L2 survivors | 4,397 | 5,591 | 7,929 |
| L3 survivors | 3,236 | 3,715 | 2,602 |
| final hits | 2,468 | 2,218 | 2,009 |
| L2\|L1 | 0.3517 | 0.4006 | 0.3201 |
| L3\|L2 | 0.7360 | 0.6645 | 0.3282 |
| 4th-code loss | 768 | 1,497 | 593 |

First failures 0 / 16,843 / 5,327 / 593; `er = 1.002`.

## What happened
The leaf repulsion did cut the 4th-code loss from 1,497 to 593, but it was
gamed: same-prefix pair count grows with bucket size, so the encoder merged the
L1 partition (**occupancy 3 / 255 / 256**, max L1 bucket 9,876) and let L2/L3
carry the prefix. L1 became trivially predictable and information-free
(`er = 1.002`), then 68% of rows died at L2. The gate flagged the damage with
quant_error 0.1055 and effective rank 13.03. `max_collision_bucket = 9`.
The plumbing was correct: 58 tests, four-rank smoke `head_diff=0 curv_diff=0`,
leaf-gradient isolation and tangency tests pass.

## Decision
- Verified defect-free implementation, catastrophic outcome: generation nine
  closes.
- Next: make the dispersion weight independent of bucket size, or add an explicit
  L1 occupancy floor, before attacking the 4th code again. This is H5.
