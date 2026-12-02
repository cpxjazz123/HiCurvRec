# Issue #476 run log

- Mode: `FROZEN`; code acceptance only, no Stage2/Stage3/replay.
- Candidate copied from baseline `TIGER_2018_graphcoord_rq` commit
  `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a`.
- Added `graphcut2.py`: global L2 membership, L3-residual hetero trigger,
  normalized-cut split and cross-density structural merges.
- Trainer keeps L1 baseline, sets only L2 centers from the receipt, then runs
  L3 baseline on the resulting residual.
- Tests: `37 passed`; real init evidence: 25 eligible, 17 feasible splits,
  8 no-edge unsplittable, 256 unique centers.
- Loss/gradient `loss_invariance.json` equal; four-rank DDP `ddp_smoke.txt`
  passed.
- No training, Stage2, Stage3, replay, SID export or score read executed.

- Candidate/evidence commit `a54ee65`; no training.
