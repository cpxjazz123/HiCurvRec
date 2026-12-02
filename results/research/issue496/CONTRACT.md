# Issue #496 contract — joint triangle + 4-ring motif diffusion (`graphm34`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm34_rq` copies the frozen baseline and
replaces the issue #378 diffusion coordinate with the spectral coordinate of a
**separately normalized, linearly fused** motif operator:

$$S_\triangle = D_\triangle^{-1/2} A_\triangle D_\triangle^{-1/2},\qquad
S_\square = D_\square^{-1/2} A_\square D_\square^{-1/2},$$

$$S_{\text{comb}} = 0.7\,S_\triangle + 0.3\,S_\square,\qquad
G_{\text{comb}} = S_{\text{comb}} + 0.5\,S_{\text{comb}}^2\ \text{(diag removed)},$$

with `A_△ = A² ⊙ A` and `A_□` the de-chorded 4-ring motif of #495 (`C ≥ 2`,
top-50 per row, max-symmetrised).  A node is valid when `d_△ > 0` **or**
`d_□ > 0`; the rank-32 truncated SVD (`seed=42`, sign rule) is column-standardized
over the valid rows.  Training path: unchanged baseline readout on `q1+q2+q3`,
Huber `δ=1.0`, ramp `0→0.02` over epochs 501–1000.

## Target identity

`results/research/issue496/motif_tri_sq_coords.npz`, sha256
`c7e5f122e7fbc75d0c07eef110491db03ca0f7cdcda53c79a958bd1a51cbf689`, digest
`a42651cdb67cfd49297c4611ab626e8b83c89d32326e6ff688935fe69e454aee`, rule
`curvature_gain.joint_motif_diffusion.v1`.  Coverage: 9,761 valid / 161 masked
(union-complement; 2,070 triangle-free, 167 square-free, 6 of which have neither).

## Root cause targeted

#488 (triangle only) is the strongest single motif (+375 vs `base_rq`) but loses
2,030 nodes and its L3 conditional survival is 0.736; #495 (4-ring only) covers
98.32% and has the lowest L1 first failures but a noisier L2.  #496 fuses the two
normalized operators so the co-occurrence of a closed triangle and a chordless
4-ring determines the coordinate instead of either alone.

## Causal path and falsifiable predictions

- Prediction: beats both single motifs on `test_R@10` and narrows the gap to
  R2 163.
- Null: the fusion adds nothing beyond the stronger single motif; the paired
  difference vs `graphm3` is ≤ 0.
- Topology controls: forest → `S_comb = 0`; `K4` → `S_comb = 0.7 S_△`;
  pure `C4` → `S_comb = 0.3 S_□`; pure `C5` → zero.

## Paper / reference comparison

| module | source specification | reference implementation | this project |
|---|---|---|---|
| triangle/4-ring motifs | #488 / #495 frozen definitions | `tests/test_graphm34.py` synthetic graphs | `graphm34` |
| normalized fusion | issue #496 §2.2 | explicit 0.7/0.3 linear combination assertion | `graphm34.motif_matrix` |
| SVD + schema | #378/#488 frozen helpers | `graphcoord` (unchanged) | reused |

## Boundaries

`FROZEN`; frozen inputs as in the issue; single run, seed 42, no ablation/multi-seed (§19g).
