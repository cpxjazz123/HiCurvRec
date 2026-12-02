# Issue #529 verdict — the leaf repulsion was gamed: L1 collapsed to 3 codes

## Final numbers (single formal run, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_geosplit`** | **2,009** | — | — |
| `graphm3` (core reference) | 2,468 | **−459** | −1.853 |
| #528 `graphm3_geoalign` | 2,218 | −209 | −0.844 |
| `base_rq` | 2,093 | −84 | −0.339 |
| R2 163 `graphcoord` | 2,550 | −541 | −2.184 |
| R2 123 `beh_rq` | 2,566 | −557 | −2.249 |

`test_R@10 = 0.0810996286129501`, `test_R@5 = 0.0658808331987728`.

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

First failures 0 / 16,843 / 5,327 / 593; `er = 0.9939 / 0.9921 = 1.002`.
The 4th-code target was hit (1,497 → 593), but the mechanism obtained it by
**merging the L1 partition**: occupancy is **3 / 255 / 256** (max L1 bucket
9,876). L1 survives trivially because it carries no information (`er = 1.002`:
positive and negative hit rates are equal), then 68% of rows die at L2 and 67%
of the rest at L3.

## Why it collapsed
The dispersion loss sums `relu(cos)^2` over same-(L1,L2) pairs. A larger L1
bucket means more pairs and (after the encoder spreads leaf directions) a lower
average cosine, so the cheapest descent path is to **merge L1 codes while L2/L3
absorb the prefix information**. The check `max_collision_bucket = 9` confirms
the 4th-code problem was solved locally, not globally. The gate flagged the
damage: quant_error 0.1055 (> 0.100), effective rank 13.03 (> 8.0).

## Hypothesis outcome
- H1 REFUTED: 2,009 ≤ 2,468.
- H2 REFUTED: 4th-code loss did fall (593) but L2/L3 collapsed more.
- H3 REFUTED: quant_error/rank left the band and L2|L1 fell to 0.3201.
- H4 SUPPORTED: leaf dispersion gradient isolation and tangency tests pass; the
  failure is the reward, not the plumbing.
- New H5 (untested): any same-prefix pair-count reward must be normalised or
  capped per bucket, otherwise the encoder can game it by merging the partition.

## Decision
Verified implementation, catastrophic outcome: generation nine closes. The next
mechanism must make the dispersion weight **independent of bucket size** (or add
an explicit L1 occupancy floor) before touching the 4th code again.
