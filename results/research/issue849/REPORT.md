# Issue #849 REPORT — five-motif v23 close-out diagnosis (no training)

## 1. Inputs

Frozen v23 Stage2 SIDs (wedge #836, m4 #828, m3 #840, recip #844, ffl #848), their Stage3
`STAGE3_ANALYSIS.json` first-loss blocks, the five frozen geokernel coordinate targets
(#834/#827/#839/#843/#846), and each motif's frozen weighted adjacency rebuilt from its own tree
(`export_motif.py`, stored as `adj_<motif>.npz`; nnz 7,156–786,506).

## 2. Method

For each motif: rank-32 diffusion coordinates under nine legal operators
(β ∈ {0, 0.25, 0.5, 0.75, 1}; symmetric / one-sided / row normalization; whitening), all through
`zero_diag`'s exact operator route (setdiag → eliminate → explicit diagonal subtraction), with the
degenerate-group canonicalisation copied from `graphcoord`. Metrics: orthogonal Procrustes vs the
v23 base, L1 η² (variance of the target explained by the 256 frozen L1 codes), nearest-centroid
accuracy and margin (reported but unstable at the tie scale), plus effective rank / top-1 share.

Solver: PROPACK (tol 1e-8) everywhere except m3, where PROPACK mis-resolves the top-32 subspace and
the tree's ARPACK path is used (base reproduced to 1.9e-15 by the tree builder). The baseline
rebuild reproduces the frozen targets to 2.5e-8 on four motifs.

## 3. Results

See `DIAGNOSIS.md` (full per-variant table) and `DIAGNOSIS.json` (machine record).

| motif | base η²(L1) | β0 | β.25 | β.75 | β1.0 | row-norm | one-sided | rebuild floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wedge | 0.2931 | 0.2736 | 0.2914 | 0.2945 | 0.2956 | 0.0516 | 0.1548 | 2.5e-8 |
| m4 | 0.2195 | 0.2230 | 0.2249 | 0.2203 | 0.2383 | 0.1120 | 0.1684 | 2.5e-8 |
| m3 | 0.1857 | 0.1709 | 0.1874 | 0.1866 | 0.1872 | 0.1092 | 0.1220 | 0.247 (storage order) |
| recip | 0.3793 | 0.2178 | 0.3325 | 0.3864 | 0.3980 | 0.2226 | 0.3460 | 2.5e-8 |
| ffl | 0.1294 | 0.1140 | 0.1451 | 0.1251 | 0.1234 | 0.1192 | 0.1294 (base) | 2.4e-8 |

Cross-motif (n=5): pearson(L1 first, hits) = −0.628; pearson(η², L1 first) = −0.422;
pearson(margin, L1 first) = +0.505; pearson(l1_hard_er, L1 first) = −0.372.

## 4. Engineering findings

- ARPACK (`graphcoord.truncated_svd`, 10k iterations at tol 1e-10) stalls on clustered spectra;
  PROPACK solves the same truncation in 1.6 s (recorded per cell in `svd_method`).
- SciPy 1.13.1 `setdiag(0.0)` on a non-canonical CSR also reshapes off-diagonal entries; the
  diagnostic reproduces `zero_diag.zero_diag_diffusion_matrix` exactly.
- The CSR round-trip is order-sensitive for m3; its deltas use the rebuild base and the
  frozen-vs-rebuild offset is reported (2.469e-1).

## 5. Verdict

Negative Pareto result: no single legal operator choice dominates v23 on all five motifs, per-motif
optima conflict (which would require forbidden motif branching), whitening is an identity, and the
L1-separability proxy does not predict the Stage3 L1 first-loss. No v24 candidate, no training.
