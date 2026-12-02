# Issue #511 diagnosis — third generation: geometry in the residual recurrence, Euclidean selection

## Observation

| run | mechanism | L1 occupancy / L3 collision | `l1_hard_er` | L2 prefixes | `L2|L1` | R@10 (hits) |
|---|---|---:|---:|---:|---:|---:|
| `graphm3` (#488) | Euclidean residual VQ + point Huber | `239` / `0.0713` | `13.436` | 5,671 | `0.3517` | `0.099629` (2,468) |
| #507 | absolute geodesic VQ + geodesic readout | `218` / `0.0865` | `10.653` | 5,561 | `0.3281` | `0.093573` (2,318) |
| #509 | Euclidean VQ + readout product manifold + pairwise relational loss | `250` / `0.0424` | `17.907` | 6,237 | `0.2666` | `0.084814` (2,101) |

Both audits and the #509 run are faithful implementations, so the two failures
are structural:

1. **#507**: absolute geodesic distance in the *code-assignment metric*
   distorts the codebooks (occupancy 239→218, collision 0.0713→0.0865,
   `l1_hard_er` 13.44→10.65) and heavy-tailed target radii overflow the
   `sinh` domain.
2. **#509**: keeping the VQ Euclidean fixes the codebooks (250 occupancy,
   0.0424 collision, ER 17.91) but the readout's pairwise relational loss at
   `λ_rel=1` (initial `rel=0.2806` vs `coord=0.0603`) overrides the pointwise
   motif regression (`audit_loss` 0.0452→0.0647) and fragments L2 prefixes
   (5,671→6,237; `L2|L1` 0.3517→0.2666), losing the +409 L1 hits.

## Candidate root causes (third generation)

| id | cause | status before the run |
|---|---|---|
| H48 | curvature in the VQ metric is what corrupts the codebooks | SUPPORTED (#507/#509) |
| H49 | unbounded geometry on heavy-tailed coordinates is unsafe | SUPPORTED (#507) |
| H52 | full-weight pairwise alignment competes with pointwise regression | SUPPORTED (#509) |
| H53 | curvature can act inside the **residual recurrence** (Möbius composition of the three quantized levels) while selection/KMeans stay tangent-Euclidean: the codebooks keep the #509 health and the geometry changes only how residuals and the final latent are assembled | UNTESTED |
| H54 | exact `c=0` degeneration guarantees the mechanism cannot lose to `graphm3` through implementation drift; any difference comes from the learned curvature | UNTESTED |
| H55 | the learned mixed-sign curvature yields a positive gain versus `graphm3` | UNTESTED |
| H56 (null) | curvature in the recurrence is neutral; the mechanism reproduces `graphm3` | UNTESTED |

## Why the new mechanism acts on the root causes

- H48: code assignment and KMeans run on the tangent vectors with the plain
  Euclidean metric (same `VQLayer` code, same `random_state=42`), so curvature
  cannot move the selection metric.
- H52: no pairwise distance loss at all; only the content reconstruction and
  the frozen pointwise motif Huber drive the curvature. The readout stays a
  linear head on `ẑ`.
- H49: the `C^∞` bounded compression
  `v/sqrt(1+1.2·a(c)·‖v‖²)`, `a(c)=sqrt(c²+ε²)−ε` keeps
  `sqrt(|c|)·‖ṽ‖ < 0.913` for every input, so `exp0/log0` never reach the
  boundary and `c=0` is the exact identity.
- H54: at `α=0` (`c=0`) every primitive is the identity, so the whole forward
  and its gradients reduce to the Euclidean stack bitwise.

## Six pre-training answers

1. **Problem**: two generations of curvature lost to Euclidean while each
   fixed the other's defect; can curvature be used without either distorting
   the codebook or competing with pointwise supervision?
2. **Evidence**: #507 occupancy/ER/collision collapse; #509 relational loss
   dominance and L2 fragmentation, with a healthy codebook.
3. **Mechanism action**: move geometry into the Möbius residual recurrence and
   the final latent assembly; keep selection/KMeans tangent-Euclidean; keep
   the loss purely pointwise; isolate `∂quant_loss/∂α`.
4. **Substantive difference**: no pairwise loss, no geodesic selection, signed
   per-subspace curvature with exact zero degeneration, and a mathematically
   bounded compression.
5. **Judgment**: zero-curvature equivalence test, left-cancellation identity,
   quant-loss α-isolation, finite/non-zero α gradients at `α=0`, SID occupancy/
   ER/collision, and paired R@10 vs `graphm3`.
6. **Knowledge if it fails**: separates "curvature in the recurrence" from
   "curvature anywhere"; a neutral result bounds the value of geometric
   residual composition for this target.
