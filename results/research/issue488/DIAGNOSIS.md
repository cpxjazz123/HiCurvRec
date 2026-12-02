# Issue #488 diagnosis

## Observation

The four previous local-topology full-chain experiments all kept the plain
co-occurrence diffusion coordinate and added local topology as either an
initialization perturbation (#479/#480), a training-time scalar role (#482) or
an L2 hard-code readout (#485).  #485 measured the failure mode most clearly:

| candidate | intervention | R@10 | L1 first failures | L2 first failures | L1 occupancy |
|---|---|---:|---:|---:|---:|
| R2 163 `graphcoord` | plain diffusion coordinate | `0.10293880187308252` | 12,318 | 8,108 | 247–250/256 |
| #485 `graphsq` | 4-ring scalar on the L2 dual hard code | `0.08473276279670595` | 195 | 11,341 | 72/256 |

The #485 loss cannot be attributed to its target (which was verified
non-popularity) or to its gradient route alone: the run simultaneously collapsed
the L1 Sinkhorn occupancy, which removes most of the beam's coarse pruning
information.  That is an observation; the causal split is not established
(no ablation is allowed by §19g).

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | Triangle-motif spectral coordinates carry a trainable item signal distinct from content. | `results/research/issue488/graphm3_stats.json`: 73,447 motif edges, 204,756 triangles, 7,852 valid / 2,070 masked; unit tests pin forests/`K4`/`C4` | SUPPORTED (definition verified, training effect untested) |
| H2 | The #485 regression class belongs to its *new gradient destination*, not to structural supervision as such. | #485 L2 book reorganised (between-code `y_sq` variance 0.29 -> 0.95) while L1 collapsed | SUPPORTED (observational) |
| H3 | Replacing only the distilled geometry (same readout, same STE vector, same ramp) preserves the baseline's codebook stability. | not trained yet | UNTESTED |
| H4 | Any structural target is dominated by degree popularity. | issue #485 degree-bucket gate; #488 uses a motif-filtered adjacency with no scalar popularity term | REFUTED for the target definition |
| H5 | The plain diffusion coordinate is the only usable graph signal; motif geometry cannot beat the content baseline. | not trained yet | UNTESTED |

## Root-cause evidence used

- `results/research/issue485/stage3_analysis.json`: L1 first failures fell to 195
  because L1 kept 72/256 codes (max bucket 5,217); L2 first failures rose to
  11,341 and conditional `L3|L2` fell to 0.254.
- `results/research/issue485/VERDICT.md` §4: the L2 readout did move the L2 code
  (between-code target variance 0.289 -> 0.946), so the failure was not "the term
  was too weak".
- `results/research/issue378/graph_coords_meta.json`: the baseline diffusion
  target, its rank, seed and row-recompute tolerance (reused verbatim).

## Six pre-training answers

1. **Specific problem**: the graph signal injected by the previous mechanisms
   destabilised the codebook allocation; the remaining question is whether a
   purely geometric substitution into the *existing* readout can beat content.
2. **Evidence**: #485's L1 collapse and the -1.82 pp paired loss; #482's -0.41 pp
   with a different new gradient destination.
3. **Mechanism action**: it keeps the baseline readout and STE vector exactly and
   replaces only the target array with `A_⊥` spectral coordinates, so the encoder
   receives the same kind of gradient the baseline already tolerates.
4. **Substantive difference vs the failed mechanisms**: no new codebook-gradient
   destination, no per-code scalar regression, no L1/L2 routing; the change is
   confined to the frozen target file plus the hash-bound loader.
5. **Resolution metric**: Stage3 `test_R@10` paired against `base_rq`
   (`0.08449055385112224`), R2 163 and R2 123, plus L1/L2/L3 first-failure
   decomposition, conditional survival and the per-layer occupancy.
6. **Knowledge if negative**: distinguishes "triangle topology carries no
   trainable signal beyond content" from "the signal exists but the routing
   destroys the codebooks" — the two explanations the previous campaign could not
   separate.

## What remains uncertain

Whether a spectral target that excludes non-triangle edges is still dense enough
to cover the catalogue: the motif filter masks every node without a closed
triangle edge, and the masked fraction is measured in `graphm3_stats.json`.  If
coverage is much below the baseline's 99.6%, a null result cannot distinguish
"no signal" from "too few supervised nodes"; the verdict must state which case
applies.
