# Issue #495 contract — de-chorded 4-ring motif spectral coordinates (`graphm4`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm4_rq` copies the frozen baseline and
**replaces** the issue #378 diffusion coordinate with the spectral coordinate of
the de-chorded 4-ring parallel-replacement motif, exactly parallel to #488's
triangle version.

For the frozen binary 2018 graph `A`:

$$C = A^2,\quad \tilde C_{uv}=\begin{cases}C_{uv} & C_{uv}\ge 2,\ u\ne v,\ A_{uv}=0\\ 0 & \text{otherwise}\end{cases}$$

per-row top-50 by `(C desc, index asc)`, then
$A_\square(u,v)=\max(\tilde C_{uv},\tilde C_{vu})$.  Normalize
$S_\square = D_\square^{-1/2} A_\square D_\square^{-1/2}$,
$G_\square = S_\square + 0.5 S_\square^2$ (diagonal removed), take the
deterministic rank-32 truncated SVD (`UΣ`, seed 42, largest-magnitude sign rule)
and standardize each column over `d_□ > 0`.  Nodes with `d_□ = 0` (9 isolated +
31 degree-one + 127 four-ring-free = 167) are masked.

Training path: unchanged baseline readout `head: R^32 -> R^32` on the public
cumulative STE vector `q1+q2+q3`, Huber `δ=1.0`, ramp `0→0.02` over epochs
501–1000; codebooks, Sinkhorn, reconstruction and export untouched.

## Target identity

`results/research/issue495/motif_sq_coords.npz`, sha256/digest recorded in
`graphm4_stats.json`, rule id `curvature_gain.square_motif_spectral.v1`.  The
schema equals #378/#488 so `graphcoord.GraphTarget` verifies row recomputation
and input hashes; the trainer checks the file sha256 before loading.

## Root cause targeted

#488 showed a pure single-motif spectral target beats `base_rq` by +375 hits
(+1.51 pp) but loses 82 hits versus R2 163, with its main weakness being
triangle coverage (79.14%, 2,030 masked nodes).  #489 measured that the
de-chorded 4-ring motif covers 98.32% (167 masked).  #495 isolates the two
variables: same readout, same ramp, same rank, only the motif changes from
`A_△` to `A_□`.

## Causal path and falsifiable predictions

- Prediction: beating `base_rq` by more than #488's +375 hits, because the
  target covers 19 percentage points more of the catalogue.
- Stronger prediction: closing #488's −82 gap to R2 163.
- Null: the 4-ring motif is a noisier signal and the extra coverage does not
  translate into recall; the paired difference against `base_rq` is smaller than
  #488's.
- Topology controls: pure C4 → non-zero `A_□` (opposite pairs weight 2); pure C5,
  forests and `K4` → `A_□ ≡ 0`; direct edges never survive.

## Paper / reference comparison

| module | source specification | reference implementation | this project |
|---|---|---|---|
| de-chorded 4-ring motif | issue #495 §2.2 | explicit pair enumeration in `graphm4_reference.py` | `graphm4.square_motif_adjacency` |
| normalized propagation | issue #495: `S + 0.5 S²` | frozen `graphcoord` helpers (unchanged) | `graphm4.motif_matrix` |
| SVD coordinates | issue #378 frozen builder | `graphcoord.truncated_svd` | reused |
| readout + ramp | baseline #378 | `graph_coordinate_loss` | reused |

## Boundaries

- `FROZEN`: candidate tree, tests and issue evidence only.
- Frozen inputs: `train.parquet 813b24be…`, `undirected.npz 21307d05…`,
  `item_ids.npy d425d664…`; no valid/test behaviour, no curvature, no `beh` pairs.
- One formal run, seed 42, no ablation, no multi-seed (§19g).
