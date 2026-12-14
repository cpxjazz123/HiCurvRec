## #1194 deadlock fixed (no training)

- Ignored Stage2 `_runs` and Stage3 runtime log/checkpoint products so a
  completed Stage2 cannot make Stage3's `expected_sha` lock fail as "dirty".
- Any source/script/test change or unignored file still fails closed; added a
  regression test for both branches.
- `issue1193` receipt verifies OK; SHA/runtime lock tests **9 passed**.
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation.
