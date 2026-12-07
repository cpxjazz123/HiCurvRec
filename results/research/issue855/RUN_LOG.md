# Issue #855 RUN_LOG — final verification (no training)

- INFRA_MODE FROZEN; no training; no candidate/model/tools/Stage3/assets edits.
- `verify_reference.py`: one shared v23 kernel formula (single implementation, no motif branch/lookup/K_-*K_+)
  applied to the five frozen calibrations + motif adjacencies; kernel weights, coordinate rebuild,
  Procrustes, effective rank, K≡1, positivity/finite, diagonal and symmetry checks.
- `crosscheck.py`: SUMMARY_V23.json vs stage2_metrics, target identities, test_final, Stage4 audits,
  R2 ledger (key = arm + SID sha12), REPLAY.log, and the 20 model/*.py files.
- `test_verify_v23.py`: read-only acceptance test over both JSONs.

## Results (commands and logs in this directory)

- VERIFY_REFERENCE.log: EXIT=0; weights_vs_tree_max_abs = 0.0 and kernel_distribution_vs_identity_max_abs = 0.0
  on all five motifs; Procrustes 2.42e-8..2.52e-8; max|Δcoord| ≤3.3e-6; K≡1 true; all weights positive/finite,
  diagonal zero; undirected arms symmetric, ffl directed (stored order, one-sided).
- CROSSCHECK.log: overall PASS; model/*.py 20/20; all five arms SID/target/test_final/checkpoint/Stage4/R2/replay consistent.
- PYTEST.log: 3 passed.
