# Issue #498 contract — directed FFL motif diffusion (`graphffl`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphffl_rq` copies the frozen baseline and
replaces the issue #378 diffusion coordinate with the spectral coordinate of the
directed feed-forward-loop motif on the frozen 2018 **forward** graph `B`
(`assets/behavior_graph_2018/forward.npz`, sha256 `775f99b7…`):

$$W_{\text{FFL}} = B \odot (B^2 + B B^T + B^T B)\ \text{(diag }0\text{)},\qquad
A_{\text{FFL}} = W_{\text{FFL}} + W_{\text{FFL}}^T,$$

$$S_{\text{FFL}} = D^{-1/2} A_{\text{FFL}} D^{-1/2},\qquad
G_{\text{FFL}} = S_{\text{FFL}} + 0.5 S_{\text{FFL}}^2\ \text{(diag removed)}.$$

Edges only survive when they take part in at least one transitive triangle
`a→b, b→c, a→c`; directed 3-cycles and weakly closed edges vanish.  The rank-32
truncated SVD (`seed=42`, largest-magnitude sign rule) is column-standardized
over `d_FFL > 0`.  Training path: unchanged baseline readout on `q1+q2+q3`,
Huber `δ=1.0`, ramp `0→0.02` over epochs 501–1000.

## Target identity

`results/research/issue498/motif_ffl_coords.npz`,
sha256 `35653c7341109bd0fd29c92e6aa0483aa3bc2d81631f216a6ea415b93bfa8126`,
digest `930bd7477e973a12…`, rule `curvature_gain.ffl_motif_diffusion.v1`.
Coverage: 7,432 valid / 2,490 masked; 118,942 directed edges, 68,017 motif
undirected edges, 265,123 FFLs.

## Root cause targeted

#488's undirected triangle motif is the strongest graph target so far
(0.099629) but ignores transition direction.  #498 tests whether *temporally
consistent* closure (FFL) is a better inductive bias than undirected closure on
the same baseline path.

## Causal path and falsifiable predictions

- Prediction: beats `graphm3` (0.099629) and narrows the gap to R2 163.
- Null: the FFL filter removes so much of the catalogue (masked 2,490, coverage
  75.1%) that the coordinate is no better than `base_rq`.
- Topology controls: directed 3-cycle → `A_FFL = 0`; transitive triangle → every
  edge weight 1 after symmetrisation; forest / non-transitive V → 0.

## Paper / reference comparison

| module | source specification | reference implementation | this project |
|---|---|---|---|
| FFL edge algebra | issue #498 §2.2 | synthetic directed cycles/triangles in the tests | `graphffl.ffl_adjacency` |
| normalized propagation | issue #498 | frozen `graphcoord` helpers | `graphffl.motif_matrix` |
| target hashing | issue #488 schema; forward-graph identity | `FFLTarget` row-recompute + digest | `graphffl.FFLTarget` |

## Boundaries

`FROZEN`; frozen inputs as listed (forward graph, item map, train parquet);
single run, seed 42, no ablation/multi-seed (§19g).
