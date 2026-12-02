# Issue #513 diagnosis — fourth generation: identifiable curvature in both ends, no self-cancellation

## Observation (three generations, same 24,772 rows, same frozen #488 target)

| run | mechanism | occupancy / collision | ER | `L2|L1` | final curvature | R@10 |
|---|---|---:|---:|---:|---|---:|
| `graphm3` | Euclidean VQ + point Huber | `239/0.0713` | 13.44 | 0.3517 | 0 | 0.099629 |
| #507 | geodesic VQ + geodesic readout | `218/0.0865` | 10.65 | 0.3281 | `[-0.219,-0.209,-0.195]` | 0.093573 |
| #509 | Euclidean VQ + pairwise relational readout | `250/0.0424` | 17.91 | 0.2666 | `(0.146,0.103)` | 0.084814 |
| #511 | tangent VQ + Möbius recurrence + `log0` return | `230/0.0794` | 16.55 | 0.3650 | `~ -5e-6` | 0.093452 |

## Root causes carried forward

- H48: geometry in the VQ selection metric corrupts the codebook (#507).
- H52: a high-weight pairwise loss overrides pointwise regression and fragments L2 (#509).
- H58 (#511 finding): the `exp0 → tangent VQ → Möbius → log0` loop is self-cancelling: zero-error left cancellation forces `ẑ ≈ z̃`, so the curvature signal is nearly eliminated; measured mean radius 0.17 and weight decay drove `|c|` from `2e-4` to `5e-6`.
- H59 (#511 finding): `sqrt(c²+ε²)−ε` is not exactly zero in float32 (`7.3e-12`), perturbing KMeans and changing the whole SID layout.

## This round's mechanism against each cause

- H48/H52: the VQ and KMeans are copied unchanged; the loss is only content reconstruction plus the frozen pointwise Huber. Geometry enters through two **Gyro-Linear** layers (readout head and decoder first layer) that share four signed curvatures.
- H58: no `exp0/log0` loop. The signed geodesic-hyperplane distance has the first-order curvature term `−(c/6)r³μ(1−μ²)`, which is odd in `c`, cannot be absorbed by a linear layer and cannot cancel; both the reconstruction and graph losses drive `α`.
- H59: `a(c)=c²/sqrt(c²+ε²)` is exactly `0.0` at `c=0`; the cold path uses `F.linear` bitwise; `weight_decay=0` and `lr=5·LR` for the curvature group prevent decay.

## Competing hypotheses

| id | statement | prior |
|---|---|---|
| H60 | A signed Gyro-Linear head + decoder first layer with identifiable curvature yields a positive gain over `graphm3` | UNTESTED |
| H61 | The mechanism is neutral (statistically reproduces `graphm3`) | UNTESTED |
| H62 | Curvature still decays or stays inert, so the run is again a layout variant without gain | UNTESTED |

## Six pre-training answers

1. **Problem**: three generations failed to turn curvature into recall; #511 showed the geometry was self-cancelling and numerically inactive.
2. **Evidence**: #511 curvature `2e-4 → 5e-6`, left-cancellation identity, radius 0.17, `a(0)=7.3e-12`.
3. **Why the new mechanism acts**: an odd-in-`c` signed distance with an explicit cubic term at `c=0`, driven from two ends, no invertible pair of maps to cancel it.
4. **Substantive difference**: no manifold exponential/logarithm in the forward path at all; only signed geodesic hyperplane distances; shared curvatures across decoder and readout; zero weight decay and 5× LR.
5. **Judgment**: bitwise cold equivalence, branch continuity/derivative tests, sign-identifiability training test, curvature trajectory magnitude, and paired R@10 vs `graphm3`.
6. **Knowledge if it fails**: isolates whether identifiable, non-cancelling curvature can help at all; a neutral/negative result bounds the whole readout-geometry direction.
