# Issue #1202 contract (Stage-2 only; no training)

- Use event/row-level isolation: construction reads only rows before each
  user's last two training rows; it must not consume support or evaluation rows.
- Do not globally delete an undirected key merely because it appears in a later
  support/evaluation event.  A pair present earlier in a user's history remains
  legitimate construction history.
- Remove evaluation pairs already present in construction from the offline
  evaluation only; keep support/evaluation row slices disjoint; never read
  validation or test.
- Require `k > 0`; groups 2 and 3 must backfill the same positive number of
  filtered edges with identical weight, and group 2/3 graphs must have more
  edges than group 1.
- Add an end-to-end `build_payload`/builder entry test that observes `k > 0`.
- No Stage2/SID/Stage3/Stage4/R2/training/Stage3 evaluation/replay.
- `model/*.py` 4/4 and codebooks 256/256/256 unchanged.
