# Issue #456 run log

- 2026-12-02: read issue; mode `FROZEN` (issue explicitly says implementation and
  code acceptance only; no training/analysis/report task).
- Baseline source: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`, commit
  `0e17b4c1a`; copied file-for-file, then changed `ARM_NAME` and removed the
  baseline's own arm-name guard.
- Added `graphtri.py`: verified 2018 graph/train assets, triangle closure,
  degree-bucket diagnostics, detached code bias and fingerprints.
- Added first-level bias support in the candidate quantizer; the frozen second/
  third-level Sinkhorn settings and KMeans path are unchanged.
- Wired epoch-level bias refresh and export-time clearing in `train_rqvae.py`.
- `tau_stats.py` -> `results/research/issue456/tau_stats.json`.
- `pytest ... -q` -> 42 passed in 24.64s (`pytest.txt`).
- `torch.distributed.run` four-rank gloo smoke -> exit 0; `DDP_OK world=4 ...`
  (`ddp_smoke.txt`).
- No training, Stage3, replay, or baseline retraining was started.

Commit to be recorded after push.
