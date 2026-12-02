# Issue #505 diagnosis

## Observation

The real-edge motif series plateaus at the closed triangle:

| candidate | R@10 | hits |
|---|---:|---:|
| `graphm3` (closed triangle) | 0.099629 | 2,468 |
| `graphwedge` (open wedge) | 0.098942 | 2,451 |
| `graphm3w` (0.5/0.5 mix) | 0.097974 | 2,427 |
| `graphm34` (triangle + 4-ring) | 0.093896 | 2,326 |
| `base_rq` | 0.084491 | 2,093 |

All are Euclidean: codes, residuals and the readout live in flat space. Nothing
yet tests whether the *geometry* of that space caps the gain.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H42 | A learnable constant-curvature representation better matches the motif geometry and beats `graphm3`. | curvature of hierarchical/bridge motifs differs from clique-like triangles | UNTESTED |
| H43 | The task is already Euclidean-optimal: learned curvature stays ~0 and the score is unchanged. | flat plateau across motif variants | UNTESTED |
| H44 | Curvature moves but optimization/geometry mis-adaptation hurts the score. | fresh mechanism, no prior run | UNTESTED |

## Root-cause evidence used

- `results/research/issue488/stage3_analysis.json` (triangle 0.099629),
  `results/research/issue501/stage3_analysis.json` (wedge 0.098942),
  `results/research/issue503/stage3_analysis.json` (joint 0.097974),
  `results/research/issue496/stage3_analysis.json` (m34 0.093896).

## Six pre-training answers

1. **Specific problem**: is flat (Euclidean) geometry the binding constraint on
   motif-diffusion gains?
2. **Evidence**: the motif series plateau with different coverage and closure,
   so topology changes do not help; geometry has never been varied.
3. **Mechanism action**: per-level learnable curvature with geodesic code
   selection, manifold residual recursion, scale-corrected VQ/readout losses,
   all collapsing exactly to `graphm3` at c = 0.
4. **Substantive difference**: same target/readout/wiring; only the metric space
   of quantization and lookup changes.
5. **Falsifiable prediction**: `>0.099629` supports H42; `≈0.0996` with |c|≈0
   supports H43; a large |c| with a drop supports H44.
6. **What would refute the mechanism**: a significant curvature drift with a
   score loss shows the adaptation is harmful; the single frozen run decides.
