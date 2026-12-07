# Issue #869 RUN_LOG — external baseline comparison (no training)

- INFRA_MODE FROZEN; no training; no candidate/model/tools/Stage3/assets edits.
- `build_comparison.py`: for the ten ten-mechanism reproduction arms, base_rq and the five v23 arms,
  selects the latest completed generation matching n_eval=24772 / num_epochs=150 /
  completed_epochs=150, records hits/R@10/R@5/NDCG@10/@5 and the R2-archived generation where its
  SID differs, and computes deltas vs base_rq, the v23 best and the v23 mean.
- `test_baseline_comparison.py`: parses the LaTeX table and re-opens every artifact.

## Results

- BUILD.log: 16 entries; base_rq 2093; v23 best 2497; v23 mean 2372.8.
- PYTEST.log: 3 passed.
