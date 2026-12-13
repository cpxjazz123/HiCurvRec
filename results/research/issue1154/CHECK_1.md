# Issue #1154 checks

- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/tests -q`
  -> exit 0; **24 passed**; log `tests/pytest_v60.log`.
- `1024×4` accumulation source/test PASS; `grep` confirms `(total / accum)`.
- Export adapter test: wrapper L1 = Phase1; plain `get_indices` mismatch >0 and
  `assert_frozen_l1` raises.
- Manifest test: `stage2_changed=0`, SID hash pair, `STAGE2_MANIFEST.sha256`.
- Half-split pure-query helper tested; v60e has no trace/predictions, so no real
  pure-query percentage is claimed.
- No training/Stage2/SID/Stage3/Stage4/R2 command started.
