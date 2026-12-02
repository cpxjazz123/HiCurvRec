# Issue #501 contract — induced open-wedge (P3) motif diffusion (`graphwedge`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphwedge_rq` copies the frozen baseline and
replaces the issue #378 diffusion coordinate with the spectral coordinate of the
**induced open wedge (P3)** motif on the frozen undirected graph
`B` (`assets/behavior_graph_2018/undirected.npz`, sha256 `21307d05…`):

$$A_{\text{wedge}}(u,v) = B_{uv}\,(d_u + d_v - 2 - 2\,t_{uv}),\qquad
t_{uv} = (B^2)_{uv},$$

$$S_{\text{wedge}} = D_{\text{wedge}}^{-1/2} A_{\text{wedge}} D_{\text{wedge}}^{-1/2},\qquad
G_{\text{wedge}} = S_{\text{wedge}} + 0.5 S_{\text{wedge}}^2\ \text{(diag removed)}.$$

Every weight counts the non-closed two-hop paths through a real edge: an edge in a
complete clique `K_m` has `t_uv = d_u − 1` and weight 0, an isolated edge `K_2`
has weight 0, and every edge of a triangle-free cubic graph (cube `Q_3`) has
weight 4. Only real edges survive — no virtual non-adjacent entries. The rank-32
truncated SVD (`seed=42`, sign rule) is column-standardised over `d_wedge > 0`.

## Target identity

`results/research/issue501/motif_wedge_coords.npz`,
sha256 `2b11bac6204666ea1356b1cff62a7b728e239d2757cf521fd3c20bcda6d50c32`,
content digest `4f60717c…`; 115,364 undirected edges all carry a positive wedge
weight (share 1.0), mean weight 191.58, max 1,212; coverage **9,913 valid / 9
masked (99.91%)**.

## Root cause targeted

The motif series is separated by coverage and by closure: the closed triangle
(79.1% coverage) leads, the 4-ring (98.3%) uses virtual non-edges, and the
sparse motifs (FFL 74.9%, reciprocal 20.7%) fall to the bottom. No single motif
has yet combined *real edges only* with *near-full coverage*; the wedge is the
first such control and is topologically orthogonal to the triangle
(`wedge ≡ 0` on every `K_m`).

## Causal path and falsifiable predictions

- H36: the open wedge (real edges, 99.9% coverage) beats `graphm3` — the
  non-closure signal plus coverage dominates closure.
- H37: the wedge lands between `graphm4` (0.093089) and `graphm3` (0.099629) —
  coverage helps but closure is still the stronger structure.
- H38: the wedge lands at or below `graphm4`/baseline — an open local structure
  without closure carries no usable global signal.

Topology controls: `K_4` → 0 (all masked in a clique-only graph), `Q_3` →
weight 4 on every edge with non-degenerate coordinates, `K_2` → 0, closed
triangle → 0.

## Paper / reference comparison

| module | source specification | reference implementation | this project |
|---|---|---|---|
| induced P3 | issue #501 §2.2 | synthetic `K_4`, `Q_3`, `K_2`, triangle tests | `graphwedge.wedge_adjacency` |
| normalized propagation | issue #501 | frozen `graphcoord` helpers | `graphwedge.motif_matrix` |
| target hashing | #488 schema + undirected identity | `WedgeTarget` row-recompute + digest | `graphwedge.WedgeTarget` |

## Boundaries

`FROZEN`; single run, seed 42, no ablation/multi-seed (§19g).
