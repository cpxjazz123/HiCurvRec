# Issue #1202 report

## Fixed

- Event-level construction: only rows before each user's last two training rows
  feed `construction_graph`; support and evaluation rows are never consumed.
  No global support-edge deletion.  Earlier occurrences of a support key remain
  valid history.
- Evaluation isolation: 1,482 evaluation keys occur earlier in construction and
  are removed from the offline evaluation; final evaluation pairs = 20,189.
- `build_issue1196.build_payload()` is the testable entry; `main()` writes its
  outputs.  Host test observes `k > 0` and group 2/3 edge counts greater than
  group 1.
- Host result: construction 74,565; support overlap 2,104; base 68,920;
  filtered 5,645; low curvature 1,729; `k=7`.
- Groups: 68,920 / 68,927 / 68,927; group 2/3 both have 7 uniform backfills.
  Target SHAs: `0cffc137...` / `397cd3d9...` / `e7f803a6...`.
- Offline recovery: 17,887 / 17,903 / 17,887 pairs; R@10
  `0.008666 / 0.008602 / 0.008666` (diagnostic only).

## Verification

- candidate full: **53 passed in 73.61s**
- reference: **6 passed in 1.59s**
- no-host candidate: **49 passed, 4 skipped in 7.91s**
- `verify_receipts.py` for #1196/#1197/#1200/#1201: pass (see
  `receipts_verify.txt`)
- `model/*.py`: 4/4 byte-identical; codebooks 256/256/256.
- No Stage2/SID/Stage3/Stage4/R2/training/Stage3 evaluation/replay.
