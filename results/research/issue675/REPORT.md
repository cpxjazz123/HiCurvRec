# Issue #675 report — SphericalCurvQuantRQ (m3)

## Verdict

**Metric gate: 2,397 / 24,772 hits (`R@10 = 0.0967624738`), exactly S(m3)=2,397 (margin 0).** The result is **not evidence for the spherical mechanism**, because the prescribed curvature map gives **c=0**: the mean Ollivier–Ricci curvature of the m3 motif graph on a deterministic 4,096-edge exact sample is **−0.4487002**, so `c=clamp(κ̄/(1+κ̄),0,cmax)=0`, and the spherical quantizer is a no-op relative to the frozen Euclidean quantizer. The pass is a baseline-level Stage3 outcome within run variance, not an effect of spherical geodesic code assignment.

## Curvature

| item | value |
|---|---|
| ORC sample | 4,096 motif edges, seed 42, exact uniform-neighbour W1 |
| mean κ | `−0.4487002` |
| median κ | `−0.4375` |
| positive share | `0.0097656` |
| c_max | `0.02` |
| c | **0.0** |
| R | ∞ (identity maps; frozen VQLayer) |

## Stage2

| item | value |
|---|---|
| run | `stage2_aabf1a59abf94d37a4866c13ac2e4581` |
| recipe | 4 ranks × 1024, grad-accum 1, global 4096, 1000 epochs, seed 42 |
| wall time | 49 s |
| SID | sha256 `5d3f3be7b29baadc90cc43c2c12d5120215483b1113c666a6eb2a68aa3a0ef5f` |
| collision | `0.0821407` (train and layer record) |
| occupancy | `[236, 256, 256]`; L1 max bucket 192 |
| `l1_hard_er` | `13.9769145` |
| prefix hit | positive `0.0989827`, negative `0.0070819` |
| L3 refinement gain | `1.0904930` bits |
| distinct | L2 prefixes `5511`, trigrams `9107`, full `9922` |
| target | `results/research/issue488/motif_tri_coords.npz`, sha `25cc820c…` (unchanged) |

## Stage3

| item | value |
|---|---|
| generation | `Dec-06-2026_00-37-40` |
| hits / rows | **2,397 / 24,772** |
| R@10 | `0.0967624738` |
| R@5 | `0.0778701760` |
| Stage4 | PASS (`audit_20261205T134718Z`), `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/360/` |
| trace | four shards, `rank_mismatches=0` |

### Paired against references

| reference | hits | delta | delta pp | gained | lost |
|---|---:|---:|---:|---:|---:|
| baseline_ref m3 | 2,367 | +30 | +0.1211 | 422 | 392 |
| #488 single | 2,468 | −71 | −0.2866 | 382 | 453 |
| base_rq | 2,093 | +304 | +1.2272 | 886 | 582 |
| R2 163 | 2,550 | −153 | −0.6176 | 402 | 555 |
| R2 123 | 2,566 | −169 | −0.6822 | 601 | 770 |
| v2 m3 #648 | 2,301 | +96 | +0.3875 | 484 | 388 |

### First-loss and conditionals

| item | value |
|---|---|
| first loss L1 / L2 / L3 / full | 11,933 / 8,310 / 1,219 / 913 |
| conditional L2\|L1 | 0.3527533 |
| conditional L3\|L2 | 0.7308457 |
| conditional full\|L3 | 0.7241692 |
| zero-hit share L1 / L2 / L3 / full | 0.4817132 / 0.8171726 / 0.8663814 / 0.9032375 |
| ER (`l1_hard_er`) | 13.9769145 |

## Mechanism audit

The spherical module is implemented and unit-tested at synthetic c>0 (`exp/log` inverse <1e-10, geodesic metric, radius maintenance, STE gradients, 5 mutations). At the issue-prescribed c=0, `RQLayer` selects the frozen `VQLayer`; `model/*.py` changes are present but inactive. Therefore the +30 over baseline_ref is **not** attributable to spherical quantization. The issue's literal `≥2,397` gate is met with zero margin; the scientific hypothesis H1 is not established.

## Decision

Literal acceptance: passes the S(m3)=2,397 gate. Scientific caveat: because c=0, this run cannot support the spherical-curvature hypothesis; treat the metric as baseline-level and require owner review before using it as evidence for the next motif.
