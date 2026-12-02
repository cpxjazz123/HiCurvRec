# Issue #456 run log

- 2026-12-02: read issue; mode `FROZEN` (issue explicitly says implementation and
  code acceptance only; no training/analysis/report task).
- Baseline source: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`, commit
  `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a`; copied file-for-file. The
  baseline guard rejection was removed so the copied arm can run; the rest of
  the baseline is unchanged until the mechanism edits. File hashes and the
  actual diff are in `BASELINE.json` and `CANDIDATE_DIFF.patch`.
- Added `graphtri.py`: verified 2018 graph/train assets, triangle closure,
  degree-bucket diagnostics, detached code bias and fingerprints.
- Added first-level bias support in the candidate quantizer; the frozen second/
  third-level Sinkhorn settings and KMeans path are unchanged.
- Wired epoch-level bias refresh and export-time clearing in `train_rqvae.py`.
- `tau_stats.py` -> `results/research/issue456/tau_stats.json`.
- `pytest ... -q` -> 42 passed in 24.85s (`pytest.txt`).
- `torch.distributed.run` four-rank gloo smoke -> exit 0; `DDP_OK world=4 ...`
  (`ddp_smoke.txt`).
- No training, Stage3, replay, or baseline retraining was started.
- Commit `ff4b8779b` (candidate, tau report, tests, DDP smoke); final
  evidence commit `8a381201b`.
- Full test command -> `42 passed in 24.85s` (`pytest.txt`); DDP -> `DDP_OK world=4` (`ddp_smoke.txt`).
