# Issue #488 contract — triangle-motif spectral coordinates (`graphm3`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_rq` copies
`baseline/TIGER_2018_graphcoord_rq` and **replaces** the issue #378 diffusion
coordinate with the spectral coordinate of the triangle-motif adjacency.

For the frozen binary 2018 training graph `A` (no self-loops):

$$A_\triangle(u,v) = (A^2 \odot A)_{uv} = |N(u)\cap N(v)|\,\mathbb{1}[(u,v)\in E],$$

$$d_\triangle(v)=\sum_u A_\triangle(v,u),\qquad
S_\triangle = D_\triangle^{-1/2} A_\triangle D_\triangle^{-1/2},\qquad
G_\triangle = S_\triangle + 0.5\,S_\triangle^2,$$

with `diag(G_⊥) = 0`, then the deterministic `rank=32` truncated SVD coordinates
`U Σ` (seed 42, largest-magnitude sign rule), column-standardized over the nodes
with `d_⊥ > 0`.  Nodes with `d_⊥ = 0` (isolated, degree-one and triangle-free
nodes) are masked (`valid=False`, target `0.0`).

The training path is unchanged from the baseline: a linear readout
`head: R^32 -> R^32` (Xavier, zero bias) reads the public cumulative STE vector
`quantized = q1 + q2 + q3` and the Huber loss (`δ=1.0`) ramps `0.0 -> 0.02` over
epochs 501–1000.  Codebook initialization, Sinkhorn, reconstruction and export
are untouched.

## Target identity

`results/research/issue488/motif_tri_coords.npz`,
sha256 `PENDING`, content digest `PENDING`, rule id
`curvature_gain.triangle_motif_spectral.v1`.  The array schema equals issue
#378's (`raw/coords/mu/sd/valid/item_ids/content_digest` + frozen input hashes),
so `graphcoord.GraphTarget` verifies the file row by row and the trainer checks
the file sha256 before loading.

## Root cause targeted

Issue #485 showed that a position-free scalar role target routed into the L2
hard code can reorganise the L2 book while collapsing the L1 Sinkhorn occupancy
(72/256) and losing 1.82 pp of Recall@10.  #488 removes that failure mode by
keeping the readout where the baseline already has it — the cumulative
`q1+q2+q3` vector of the public STE path — and only changing the *geometry the
readout distils*: plain diffusion → triangle-motif spectral coordinates.  This
isolates "does triangle-local topology itself carry a trainable signal?" from
"does a new gradient destination destabilise the codebooks?" (route A of the
issue).

## Causal path and falsifiable predictions

- The only training-time difference from `graphcoord_rq` is the target array
  (same head, same loss, same ramp, same STE vector), so any metric change is
  attributable to the target geometry.
- Prediction: `test_R@10` exceeds the content baseline `base_rq`
  (`0.08449055385112224`); a stronger claim is exceeding R2 163
  (`0.10293880187308252`).
- Null: if the triangle-motif spectrum adds nothing beyond content, the paired
  difference against `base_rq` is indistinguishable from zero and the SID
  occupancy stays within the baseline's run-to-run band.
- Non-popularity: the target is a spectral coordinate of a motif-filtered
  adjacency; the unit tests pin `A_⊥ = 0` on forests, `A_⊥ = 2` on every `K4`
  edge and `A_⊥ = 0` on a pure 4-ring.

## Paper / reference comparison

| module | source specification | reference implementation | this project |
|---|---|---|---|
| triangle-motif adjacency | issue #488 §2.2; motif-filtered graph literature (`A² ⊙ A`) | `tests/test_graphm3.py` synthetic forests / `K4` / `C4` | `graphm3.triangle_adjacency` |
| normalized motif propagation | issue #488: `S + 0.5 S²` | independent brute-force NumPy in the test (no production import) | `graphm3.motif_matrix` |
| deterministic SVD coordinates | issue #378 frozen builder (same seed/sign rules) | `graphcoord.truncated_svd` (frozen, unchanged) | reused |
| readout + ramp | baseline #378 | baseline `graph_coordinate_loss` | reused unchanged |

## Boundaries

- `FROZEN`: only the candidate tree, its tests and issue evidence change.
- Frozen inputs only: `train.parquet` `813b24be…`, `undirected.npz` `21307d05…`,
  `item_ids.npy` `d425d664…`; no valid/test behaviour, no curvature, no `beh`
  positive/negative pairs.
- One formal run, seed 42, no ablation, no multi-seed (CLAUDE.md §19g).
