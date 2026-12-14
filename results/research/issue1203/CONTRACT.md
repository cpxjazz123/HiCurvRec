# Issue #1203 contract (Stage-2 only; no training)

- `build_issue1196.main()` must be exercised end to end with a temporary output
  directory; it must write three graph files, three target files, and
  `groups_stats.json`, with recorded SHA-256 values matching the files.
- The evaluation overlap counter must be named for its actual semantics:
  `evaluation_edges_excluded_from_eval`, not
  `evaluation_edges_excluded_from_construction`.
- `verify_receipts.py` must validate `no_host_assets.txt` skipped counts against
  `STATUS.json`; the final receipt log must cover
  #1196/#1197/#1198/#1199/#1200/#1201/#1202.
- #1199 must be explicitly marked historical/superseded.
- No Stage2/SID/Stage3/Stage4/R2/training/Stage3 evaluation/replay.
- `model/*.py` 4/4 and codebooks 256/256/256 unchanged.
