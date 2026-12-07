# Issue #849 RUN_LOG — K_geo v24 (1/5) five-motif diagnosis (no training)

- issue #849; body sha256 `e2a328e63592f6ef4e8d6d892246ca6e1cf440dadd70e42da0e72a95f908a542`
- locked repo SHA at contract: `f3ceb7958d` (main = origin/main)
- INFRA_MODE **FROZEN**; **no Stage2/SID export/Stage3/Stage4 run in this issue**
- mechanism scope: read-only diagnostics on the frozen v23 adjacencies/targets/SIDs; if a legal
  v24 candidate emerges, a new tree `TIGER_2018_graphwedge_geokernel_v24_rq/`
  copied from `graphcoord/TIGER_2018_graphwedge_rq` with tests + gloo DDP smoke, still no training.

## Frozen five-motif v23 evidence (inputs to the diagnosis)

| motif | issue | SID sha12 | l1_hard_er | P / N | C (bits) | L3 col | hits | L1 first | L2 first | L3 first | full | L2\|L1 | L3\|L2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wedge | 836 | f7d1faf4dc33 | 15.392 | 0.09200 / 0.00598 | 2.1679 | 0.0419 | 2497 | 12474 | 7727 | 1268 | 806 | 0.3717 | 0.7226 |
| m4 | 828 | 4982fe4a2dea | 13.052 | 0.07593 / 0.00582 | 2.9605 | 0.0364 | 2372 | 12419 | 7964 | 1308 | 709 | 0.3553 | 0.7020 |
| m3 | 840 | 2dde0aa605a1 | 13.255 | 0.09131 / 0.00689 | 2.2483 | 0.0790 | 2414 | 12292 | 8174 | 1047 | 845 | 0.3450 | 0.7569 |
| recip | 844 | c321a59e24e4 | 18.952 | 0.11105 / 0.00586 | 1.7949 | 0.0519 | 2289 | 12681 | 7343 | 1674 | 785 | 0.3927 | 0.6474 |
| ffl | 848 | 0679167b04ac | 11.237 | 0.05898 / 0.00525 | 2.8696 | 0.0250 | 2292 | 13600 | 7493 | 691 | 696 | 0.3293 | 0.8122 |

Source: `results/research/issue{836,828,840,844,848}/stage2_metrics.json` and
`STAGE3_ANALYSIS.json` (`candidate` block). All five finished their own Stage2/3/4 chains; no
training happens here.

## Prior refutations this issue must not repeat

- #830 H1/H2/H3 REFUTED: marginal signed local weight, amplitude maps, and transitions only move
  the target Procrustes 0.507 by <=0.066 / spectral deltas <=0.008.
- #834 H2 REFUTED (amplitude/transition identical for wedge alpha=1), H3 REFUTED (diffusion top-16
  cosine min 0.999743; 10-NN Jaccard 0.9175), H4 SUPPORTED (the quantisation boundary moves L1
  occupancy 245→243 and the L1 first-loss +243 while L2/L3 improve).

Therefore #849 tests only the *pure-operator* space left open: SECOND_ORDER, normalisation,
spectral whitening, and target conditioning, all offline on the frozen weighted adjacencies.

## Plan

1. `export_motif.py <motif>` — rebuild each motif's frozen v23 weighted adjacency (kernel entry-wise,
   stored CSR order) and freeze it in `adj_<motif>.npz`.
2. `diagnose_v24.py` — recompute rank-32 diffusion coordinates for 9 operator variants per motif;
   measure Procrustes vs v23, L1 η² / centroid margin / nearest-centroid accuracy, effective rank;
   check the baseline reproduces the frozen target coordinates.
3. Decide: v24 tree + tests + gloo DDP smoke, or a negative Pareto result with H0–Hk verdicts.

## Engineering faults found and fixed while building the offline diagnostic

1. **ARPACK stall on clustered top spectra.** `graphcoord.truncated_svd` uses ARPACK
   (maxiter=10000, tol 1e-10). On the recip β=0 operator the top singular values are
   0.89408/0.89436/0.89757 — ARPACK burned the full 10k-iteration budget; PROPACK solves the
   same LM truncation in **1.6 s**. Fix: PROPACK (tol 1e-8) + the frozen degenerate-group
   canonicalisation copied verbatim; solver recorded per cell (`svd_method`).
2. **`setdiag(0.0)` does not zero a non-canonical CSR diagonal** (SciPy 1.13.1). The first
   rebuilds of wedge/m4/m3 left non-zero diagonals: the frozen targets are 0.447/0.252/0.429
   Procrustes away (max |Δcoord| 23–99). Fix: subtract the diagonal explicitly exactly as
   `zero_diag.zero_diag_diffusion_matrix` does, then verify max|diag| == 0. After the fix the
   baseline must reproduce each frozen target (reported per motif as `reconstruction`).
3. A `def main` rewrite dropped the `if __name__ == "__main__": main()` guard; restored before
   the run (first attempt exited 0 silently).

No baseline target, SID, tree or figure is modified by any of this; all fixes live in
`results/research/issue849/`.
