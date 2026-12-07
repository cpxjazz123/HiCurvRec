# Issue #869 RUN_LOG — external baseline comparison (no training)

- INFRA_MODE FROZEN; no training; no candidate/model/tools/Stage3/assets edits.
- `build_comparison.py`: roster = `base_rq` + every canonical external-method tree under
  `stage2_RQ-VAE/reproduce/` with a completed protocol-matching Stage3 generation (21 arms; the one
  `test_final`-less tree, `TIGER_2018_hidvae_rq`, is recorded in `roster.excluded` with its reason)
  + the five K_geo v23 arms. Selection per arm: latest generation matching n_eval=24772 /
  num_epochs=150 / completed_epochs=150; records hits/R@10/R@5/NDCG@10/@5, the R2-archived
  generation where its SID differs, and deltas vs base_rq, the v23 best and the v23 mean.
- `test_baseline_comparison.py`: parses the LaTeX table, re-opens every artifact, and enforces the
  roster (no completed reproduction arm may be silently dropped; missing test_final must be listed
  in `roster.excluded`).

## Results

- BUILD.log: 27 entries (1 base + 21 external + 5 v23); base_rq 2093; v23 best 2497 (wedge);
  v23 mean 2372.80; external range 1286 (GHRQ-VAE) - 2422 (ReSID), mean 1940.24.
- PYTEST.log: 4 passed.
