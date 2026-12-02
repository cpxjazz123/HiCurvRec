# Issue #474 run log

- Mode: `FROZEN`; the Issue is a code-acceptance fix of #471 and explicitly
  assigns no analysis, training, Stage2 or Stage3 run.
- Replaced the `4x-mean` size trigger with L2-residual `hetero` and median H;
  size is only `min_split_size=30`.
- Replaced encoding-distance conservation with cross-edge-density `x(p,q)`
  structural merges; split-only/merge-only/both receipts are recorded.
- Made the split path deterministic by recomputing member means; zero-overload
  still returns untouched baseline KMeans centers.
- Removed the `low_edges` rejection; only zero-edge/degenerate graphs are
  unsplittable. Real evidence: 14 splits, 1 no-edge unsplittable, 256 centers.
- Tests: `43 passed` in `pytest.txt`.
- Real init evidence: `init_evidence.json`; loss: `loss_invariance.json`;
  DDP: `ddp_smoke.txt`.
- No Stage2, Stage3, replay, SID export or score read executed.

- Candidate/evidence commit `cb32c2d`; no training.
