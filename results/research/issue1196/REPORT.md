# Issue #1196 report: Balanced Forman event-level backfill (Stage-2 only, no training)

- Exact Balanced Forman curvature formula; C4=0, triangle=0.5, bridge negative.
- Event-level construction uses train rows before each user's last two rows;
  evaluation keys are excluded; support/evaluation slices are disjoint.
- Host: construction 74,565 edges; support overlap 2,104; evaluation overlap
  1,482 excluded; base 68,920; filtered 5,645; low curvature 1,729; k=7.
- Groups 2/3 both 68,927 edges with 7 uniform-weight-1 backfills.
- Group 3 target SHA-256 `e7f803a69293f1b8bea88eaa9378de60e4695971b6f2224c2b57f35255e9024c`;
  digest `1052a98db56a67c6d316c100c4be33252d0c99443cda60373ce6886213520eb8`.
- Offline recovery (pairs 17,887/17,903/17,887): R@10
  `0.008666/0.008602/0.008666`; mean rank `5.671/5.721/5.684` (offline only).

## Verification

- `python3.9 -m pytest tests -q`: **53 passed in 73.61s**
- no-host: **49 passed, 4 skipped in 7.91s**
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.
