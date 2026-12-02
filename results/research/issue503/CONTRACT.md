# Issue #503 contract — joint triangle + open-wedge diffusion (`graphm3w`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm3w_rq` copies the frozen baseline and
replaces the issue #378 diffusion coordinate with the equal-weight joint
coordinate of the two orthogonal direct-edge motifs on `B`
(`assets/behavior_graph_2018/undirected.npz`, sha256 `21307d05…`):

$$A_\triangle = B^2 \odot B,\qquad
A_{\text{wedge}} = B \odot (d_u + d_v - 2 - 2t_{uv}),$$

$$S_{\text{m3w}} = \tfrac12 D_\triangle^{-1/2} A_\triangle D_\triangle^{-1/2}
+ \tfrac12 D_{\text{wedge}}^{-1/2} A_{\text{wedge}} D_{\text{wedge}}^{-1/2},$$

$$G_{\text{m3w}} = S_{\text{m3w}} + 0.5 S_{\text{m3w}}^2\ \text{(diag removed)}.$$

Each motif is normalised separately before the mix, so the open-wedge weight
scale (~192 mean) cannot swamp the triangle operator. Every surviving entry is a
real direct edge — zero virtual chords. The rank-32 truncated SVD (`seed=42`,
sign rule) is column-standardised over `d_tri + d_wedge > 0`.

## Target identity

`results/research/issue503/motif_m3w_coords.npz`,
sha256 `bb69d10b5304de01869148af98be7fb16637a1dbd06ff193c7d2a923039beba4`,
content digest `518fd7af…`; 73,447 triangle edges, 115,364 wedge edges, union
115,364 = every real undirected edge (share 1.0); coverage **9,913 valid / 9
masked (99.91%)**.

## Root cause targeted

`graphm3` (0.099629) and `graphwedge` (0.098942) lead the single-motif series but
differ on 486/503 rows, i.e. their signals are complementary. `graphm34` failed
(0.093896) because the 4-ring added virtual chords. The joint operator tests
whether the two *orthogonal real-edge* structures add without dilution.

## Causal path and falsifiable predictions

- H39: the joint operator beats both singles — closure and open bridging are
  complementary on real edges.
- H40: the joint lands between `graphwedge` (0.098942) and `graphm3` (0.099629) —
  mixing only dilutes the better single motif.
- H41: the joint collapses toward `graphm34` (0.093896) — equal-weight mixing
  destroys the triangle signal as the virtual 4-ring did.

Topology controls: `K_4` carried by `S_△` alone; cube `Q_3` by `S_wedge` alone;
dumbbell mixes both and differs from each single operator; `K_2` zero.

## Paper / reference comparison

| module | source specification | reference implementation | this project |
|---|---|---|---|
| triangle operator | #488 `A_tri = B²⊙B` | frozen `graphcoord` helpers | `graphm3w.triangle_adjacency` |
| wedge operator | #501 `A_wedge` | synthetic `K_4`/`Q_3`/dumbbell/K₂ tests | `graphm3w.wedge_adjacency` |
| joint diffusion | #503 §2.3 | this candidate | `graphm3w.motif_matrix` |

## Boundaries

`FROZEN`; single run, seed 42, no ablation/multi-seed (§19g).
