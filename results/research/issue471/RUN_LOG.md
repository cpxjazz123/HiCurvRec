# Issue #471 run log

- Mode: `FROZEN` (Issue states it is code-acceptance only; no training,
  analysis or report task).
- Candidate copied from `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`
  commit `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a` into
  `stage2_RQ-VAE/TIGER_2018_graphcut_rq`.
- Added `graphcut.py`: hash-bound graph load, induced subgraphs, normalized
  Laplacian/Fiedler split, degenerate component handling, deterministic
  center-count compression and JSON receipt.
- Added `init_codebook_from_centers` and the `first_centers` path to the model;
  L2/L3, loss, gradients, assignment and export remain baseline.
- Trainer now loads the frozen training graph, builds the L1 centers, writes
  `graphcut_init.json`, records the initialization, then calls
  `raw_module.init_codebook(..., first_centers=...)`.
- Tests: `41 passed` in `results/research/issue471/pytest.txt`.
- Real initialization evidence: `init_evidence.json` (9,892 rows, T=155,
  3 splits, 256 unique centers).
- Loss/gradient receipt: `loss_invariance.json` (all equal).
- Four-rank DDP: `ddp_smoke.txt` (`DDP_OK world=4 ...`).
- No Stage2, Stage3, replay, SID export or score read was executed.

- Commit `da0748a0f74c0ebf3ad646159069d2b0f9d07f25` contains the candidate and evidence; no training.
