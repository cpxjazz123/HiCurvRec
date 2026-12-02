# Issue #500 contract — reciprocal dyad motif diffusion (`graphrecip`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_rq` copies the frozen baseline and
replaces the issue #378 diffusion coordinate with the spectral coordinate of the
bidirectional (reciprocal) dyad motif on the frozen forward graph `B`
(`assets/behavior_graph_2018/forward.npz`, sha256 `775f99b7…`):

$$A_{\text{recip}} = B \odot B^T\ \text{(diag }0\text{)},\qquad
S_{\text{recip}} = D^{-1/2} A_{\text{recip}} D^{-1/2},\qquad
G_{\text{recip}} = S_{\text{recip}} + 0.5 S_{\text{recip}}^2\ \text{(diag removed)}.$$

Only pairs with both directions survive; single-direction transitions and
directed 3-cycles vanish.  The rank-32 truncated SVD (`seed=42`, sign rule) is
column-standardized over `d_recip > 0`.

## Target identity

`results/research/issue500/motif_recip_coords.npz`,
sha256 `ece35a2f67dab9b56005da86dcfcca55fd4bc8b567237f4b47d3092b1ca288f5`,
digest `…`; 118,942 directed edges → 3,578 reciprocal undirected edges
(6.02% of directed entries); coverage **2,052 valid / 7,870 masked (20.7%)**.

## Root cause targeted

The motif series shows undirected triangle closure is the best target (+1.514 pp
vs `base_rq`), while non-triangular motifs are weaker.  #500 isolates the
simplest strong directed signal — *reversible* item pairs — and measures whether
"mutual" is a better basis than "closed".

## Causal path and falsifiable predictions

- Prediction: the reciprocal dyad beats `base_rq` because it is a strong
  behaviour signal (true reversible pairs), even if its coverage is small.
- Null: with only 20.7% coverage the target cannot move the global SID enough and
  lands at or below `base_rq`.
- Topology controls: single path → 0; directed 3-cycle → 0; bidirectional pair
  survives alone.

## Paper / reference comparison

| module | source specification | reference implementation | this project |
|---|---|---|---|
| reciprocal dyad | issue #500 §2.2 | synthetic directed graphs in the tests | `graphrecip.reciprocal_adjacency` |
| normalized propagation | issue #500 | frozen `graphcoord` helpers | `graphrecip.motif_matrix` |
| target hashing | #488 schema + forward identity | `RecipTarget` row-recompute + digest | `graphrecip.RecipTarget` |

## Boundaries

`FROZEN`; single run, seed 42, no ablation/multi-seed (§19g).
