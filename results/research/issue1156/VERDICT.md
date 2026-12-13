# Issue #1156 verdict

`INVALID_PREFIX_COUNT_FREEZE`

- SID L1 frozen: yes (0/9,922 mismatch); export `stage2_changed=0`.
- Stage3 L1 hits: 10,410 != 11,604 -> gate 1 INVALID.
- Collapse: no (0.962086 >= 0.7).
- full 1,857 <= 2,136 -> positive gate also fails.
- Half-split: unavailable under COUNT_ONLY; merged gate only.
- No rerun, no Stage4/R2, no tuning.
