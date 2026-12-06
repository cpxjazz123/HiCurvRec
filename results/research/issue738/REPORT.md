# Issue #738 — stage-two common-core analysis of the four undirected motifs

## 1. Curvature source and calibration

| motif | archive / issue | curvature source | fitted `c` | gain reference |
|---|---|---|---|---|
| graphwedge | #604 / #579 target | free-sign `curvdiff` | `[-0.3187, +0.6222, +0.6610, +0.6451]` | zero-curvature, `g=0.4051` |
| graphm4 | #663 | free-sign `curvdiff_m4` | `[+0.0604, +0.3088, +0.0694, +0.5151]` | zero-curvature, `g=0.1164` |
| graphm3 | #579 | free-sign `curvdiff_m3` | `[+0.5917, +0.5433, +0.5109, +0.3813]` | zero-curvature, `g=0.1609` |
| graphrecip | #729 | mixed-sign `curvdiff_mixed` | `[-0.9943, -0.9941, +0.4974, +0.1855]` | SVD32, `g=0.9878` |

#729/#734 use the SVD32 reference because the reciprocal zero-curvature fit is already below the adaptive fit; a zero-baseline gain would be exactly zero and the kernel a no-op. The gains are therefore **not numerically interchangeable** across the two gain conventions; the template requires the reference to be declared with the calibration.

## 2. Kernel form and cross-motif behaviour

| version | form | motif / hits |
|---|---|---|
| #579/#604 | two-scale signed double kernel `K_hyp * K_sph`; #604 adds orthogonal residual head | wedge 2,610 / **2,611** |
| #663 | two-scale double kernel with Jaccard-damped spherical factor | m4 **2,404** |
| #729 | grouped cross-subspace unified kernel, Q50 groups | recip **2,282** |
| #734 | per-block signed-curvature unified energy | recip **2,227** |

`#734`'s free-sign calibration selected all-positive curvatures; the resulting kernel is a one-sided local-cohesion family (no negative block), with aggressive weights `0.377–2.580` and 45.5% enhanced / 54.5% damped edges. `#729` forced two hyperbolic and two spherical blocks, producing genuine cross-subspace contrast and a tighter weight range `0.610–1.639`; it is 55 hits higher. This is why the common template must accept both spectra: it uses the sign of each fitted `c_k`, not a hard 2+2 grouping.

## 3. Geometry versus edge-weight shape

| motif | weight min / max / mean | enhanced / damped | hits | first-loss L1 / L2 / L3 / full |
|---|---|---:|---:|---:|---|
| wedge (#604) | 0.1606 / 1.2270 / **0.6719** | long-tail compression | 2,611 | 12,202 / 7,903 / 1,297 / 759 |
| m4 (#663) | 1.0118 / 1.0585 / 1.0333 | pure local cohesion | 2,404 | 11,858 / 8,575 / 1,176 / 759 |
| m3 (#579) | 1.0001 / 1.0941 / 1.0501 | pure local cohesion | 2,366 | 12,223 / 8,019 / 1,319 / 845 |
| recip (#729) | 0.6102 / 1.6386 / 1.0640 | 48.71% / 51.29% | 2,282 | 12,605 / 7,706 / 1,380 / 799 |

For contrast, `#727` used a one-sided spherical v2 kernel with mean `1.3252` and only 2,183 hits; `#730` added a radial envelope (`mean 1.0669`, 2,231), and `#732` used Q25/Q50 (`mean 1.0359`, 2,198). The first-loss decomposition shows the wedge gain is mostly at the L1/L2 prefix boundary (12.2k L1 losses), not a uniform full-SID improvement; m4 has the lowest L1 loss but a higher L2 loss. The useful signal is geometric separation of edge populations, not a single global weight mean.

## 4. Alignment, normalization, model invariance

- All four archived `model/*.py` files are semantically identical to their motif baselines. `graphwedge_orthogeospec` has a CRLF→LF line-ending change in `model/utils.py` (content diff empty with `--strip-trailing-cr`); no model math differs.
- All use explicit zero-diagonal diffusion, `Rank=32`, `SEED=42`, `SECOND_ORDER=0.5`; Stage2 admission is collision-based (`<0.4`).
- #604's orthogonal residual head gives only +1 over #579 (2,611 vs 2,610). It is not worth adding to the common template; it stays a stage-one evidence variant.

## 5. Shared slots versus motif-specific slots

**Shared:** unified formula, `alpha=1.0`, four product-manifold blocks, median `sigma_k`, signed `c_k`, gain `g`, explicit zero-diagonal diffusion, rank/seed/second-order, Stage2/Stage3 protocol, no graph-curvature input.

**Motif-specific:** adjacency construction (wedge/m4/m3/recip), edge list, block-distance function, frozen `c`/`g` calibration and its declared gain reference. No motif-name branches are permitted in the template.

## Conclusion
The four undirected motifs converge on one executable common core: a signed per-block energy `E=Σ c_k(1-r_k²)` inside `K=exp(g·alpha·tanh(E))`. It is exactly #734's per-block kernel, exactly #729's grouped kernel under the provided two-group reduction, and strictly returns `K=1` for zero curvature/gain. The stage-three validation protocol is frozen in `TEMPLATE.md`; first run is `graphwedge > 2,451`. No training was performed for this issue.
