# Issue #489 contract — dual-motif hierarchical coordinates (`graphhier`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphhier_rq` copies the frozen baseline and
**replaces** the issue #378 diffusion target with two positional targets that are
distilled into two quantization depths through the public STE path only.

**L1 target (16-d triangle motif).**  `A_tri = (A^2 . A)`, `S_tri =
D_tri^{-1/2} A_tri D_tri^{-1/2}`, `G_tri = S_tri + 0.5 S_tri^2` (diagonal removed),
rank-16 truncated SVD (`UΣ`, seed 42, largest-magnitude sign rule),
column-standardized over `d_tri > 0`.  Read out from `q1`:

$$\mathcal{L}_{1} = w(\text{epoch})\cdot \mathrm{Huber}_{1.0}\big(h_1(q_1)[M_\triangle],\, y_\triangle[M_\triangle]\big).$$

**L2 target (16-d de-chorded 4-ring motif).**  `C = A^2` with the diagonal and all
direct edges removed, per-row top-50 by `(value desc, index asc)`, symmetrised by
the elementwise maximum, restricted to `C >= 2`; then the same normalization,
`S_sq + 0.5 S_sq^2`, rank-16 SVD and standardization over `d_sq > 0`.  Read out
from the cumulative `q1 + q2`:

$$\mathcal{L}_{2} = w(\text{epoch})\cdot \mathrm{Huber}_{1.0}\big(h_2(q_1+q_2)[M_\square],\, y_\square[M_\square]\big).$$

`w(epoch)=0` through epoch 500 and ramps linearly to `0.01` for **each** head
(total `0.02`, the baseline's scale).  At `w=0` the training path is exactly
`model(batch)` — the `base_rq` path.  Codebooks, Sinkhorn, reconstruction and
export are untouched; both heads are outside the DDP wrapper and their gradients
are averaged across ranks.

## Target identity

`results/research/issue489/hier_motif_coords.npz`,
sha256 `391ba9bf7773c16599f953d7a7a0ce309d060f2aa96ba188d6b51cf9d6ee7b1a`,
content digest `473426342aea339ea66fae747facf751f404635bd41ebb57a4f4dc9942df2fb8`,
rule id `curvature_gain.dual_motif_hierarchical.v1`.  Coverage: triangle 7,852/9,922
valid (2,070 masked), de-chorded square 9,755/9,922 valid (167 masked); the square
motif keeps 398,562 undirected pairs.

## Root cause targeted

#485 collapsed L1 (72/256 codes) by pushing a scalar role gradient into the **L2
hard code**; #482 lost 0.41 pp with an L1 dual fragmentation readout.  Both routed
new gradients into *codebook identity*.  #489 keeps the baseline's gradient
destination (the cumulative STE vector) and instead separates *which geometry* the
coarse and fine books are asked to organize: closed triangles for L1, chordless
parallel replacement for L2.  Both heads read STE vectors, so the codebooks stay
under the quantization loss only.

## Causal path and falsifiable predictions

- Prediction: `test_R@10` exceeds the content baseline `base_rq`
  (`0.08449055385112224`); the stronger claim is exceeding R2 163
  (`0.10293880187308252`).
- Null: the two 16-d targets add nothing beyond the plain diffusion coordinate and
  the paired difference against `base_rq` is zero.
- Routing: the L1 head must read `q1` and the L2 head `q1+q2`; a swapped or
  cumulative-only route would appear in the level-gradient test.
- Non-popularity: the square motif never contains a direct edge; triangle weights
  are `A^2 . A` (unit tests pin forests, `K4`, `C4`, `C5`).

## Paper / reference comparison

| module | source specification | reference implementation | this project |
|---|---|---|---|
| triangle motif | issue #489 §2.2.1 | explicit neighbour-set brute force in tests | `graphhier.triangle_adjacency` |
| de-chorded 4-ring motif | issue #489 §2.2.2 | direct-edge removal + top-50 + max-symmetrisation | `graphhier.square_motif_adjacency` |
| SVD coordinates | issue #378 frozen builder | `graphcoord.truncated_svd` (unchanged) | reused |
| level STE vectors | RecBole RQLayer STE | recomputed per level in the wiring test | `RQLayer.forward(return_levels=True)` |

## Boundaries

- `FROZEN`: only the candidate tree, its tests and issue evidence change.
- Frozen inputs: `train.parquet 813b24be…`, `undirected.npz 21307d05…`,
  `item_ids.npy d425d664…`; no valid/test behaviour, no curvature, no `beh` pairs.
- One formal run, seed 42, no ablation, no multi-seed (§19g).
