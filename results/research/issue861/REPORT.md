# Issue #861 REPORT — curvdiff calibration input audit

## 1. Method

For each motif the frozen calibration was loaded through its own tree, the motif adjacency rebuilt,
and the edge block distances recomputed with the shared curvdiff primitive. Measured: block-distance
correlations, `block_scales` vs edge q50 mismatch, per-block variance / effective rank, k-NN (k=10)
fidelity of three coordinate variants to the motif adjacency, and a kernel counterfactual replacing
`sigma=q50` with the calibration scales.

## 2. Results

See DIAGNOSIS.md: fidelity Spearman 0.956–0.981; block variance 0.47–0.99 with effective ranks
5.4–8.0; per-block z-scoring is a no-op; the scale substitution changes the kernel on 4/5 motifs but
is a retune. No legal pure-calibration improvement with a theory basis exists.

## 3. Verdict

REFUTED — no v26 candidate; v23 stands.
