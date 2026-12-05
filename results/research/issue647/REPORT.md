# Issue #647 report

## Candidate
`TIGER_2018_graphwedge_overlapdamp_v2_rq`; target `results/research/issue647/graphwedge_overlapdamp_v2_coords.npz` (sha256 `652b6497...`); Stage2 run `stage2_6abd195a...`; Stage3 `Dec-05-2026_15-47-53`.

## Headline
- Test R@10 `2,578 / 24,772` = `0.1040691`.
- Gate A `2,481` PASS (+97 above threshold; +127 vs #501).
- #579 remains 32 hits ahead; v2 closes most but not all of the #646 regression (was -150).

## Kernel audit
| 量 | #579 | #646 v1 | #647 v2 |
|---|---:|---:|---:|
| kernel_sph_min | 1.034806 | 1.044351 | 1.033341 |
| kernel_weight_mean | 0.671892 | 0.678300 | 0.670548 |
| Jaccard mean | 0.017489 | 0.017489 | 0.017489 |

## SID / metrics
collision `0.0351744`; l1_hard_er `20.1473`; L1 pos `0.127886`; L1 neg `0.006348`; L3 refinement `0.855530 bits`; distinct L2 `6483`; distinct trigrams `9573`.

## R2
`r2:genrec/347/`.
