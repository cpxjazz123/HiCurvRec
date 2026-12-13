# Issue #1164 verdict

**NEGATIVE_VALID / V61_PREFIX_LEAK.**

The single-card v61 run completed both stages, but the Stage3 prefix leak
falsifier fired:

- L1 hits `9,411 < 11,604` (`Delta = -2,193`);
- full `1,636 <= 2,136` (`Delta = -500`);
- R@10 `0.0660423058` (above the global 0.065 floor but not the issue's
  `full > 2,136` gate);
- L3|L2 `0.9368620`; L2|L1 `0.2810541`.

G1 passed (`col1=0`, `col2=0`), so this is a design/behavioral negative, not a
pipeline fault. Stop this route; no m3/m4/wedge/ffl expansion, no Stage4/R2,
no rerank or tuning.
