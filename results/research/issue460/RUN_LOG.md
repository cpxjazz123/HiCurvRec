# Issue #460 run log

- 2026-12-02: read issue; mode `FROZEN` (implementation/code acceptance only).
- Baseline: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`, commit
  `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a`; file hashes and actual diff are
  in `BASELINE.json` and `CANDIDATE_DIFF.patch`.
- Added `graphcore.py`: frozen 2018 graph checks, exact k-core decomposition,
  degree-normalized shell role, mask, degree/Spearman/bucket diagnostics, and
  item×code L2 bias.
- Added L2-only bias plumbing in `model/layers.py` and `model/model.py`; the
  mechanism is cleared before export and reuses the #458 export statistics.
- `role_stats.py` -> `results/research/issue460/role_stats.json`:
  9,922 nodes, 9882 valid, 40 masked, 9 isolated, core-degree Spearman 0.980659,
  all degree buckets have nonzero role std; rolebar control max difference 41.5606.
- Tests: 40 passed in 16.61s (`pytest.txt`).
- Four-rank gloo smoke: exit 0, `DDP_OK world=4` (`ddp_smoke.txt`).
- No training, Stage2/Stage3, replay, or baseline retraining.
- The stage3 derived-table requirement (decode_trace_table.csv) is implemented
  globally in `results/research/issue139`; this candidate will inherit it when
  a Stage3 run is authorized.

Commit `53495c120` (candidate, role/export tests, DDP smoke, evidence).
