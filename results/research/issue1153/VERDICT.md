# Issue #1153 verdict

**Status: INVALID_PREFIX_FREEZE / NEGATIVE_FULL.** Stage3 COUNT_ONLY finished
150 epochs; `full=1,982` is below Phase 1 `2,136` and S_single `2,166`, so the
v60e residual-shape mechanism does not improve next-item recall.

The prefix-freeze condition is independently violated by the final export:
the trainer table preserves Phase-1 L1 on 9,922/9,922 items, but the final
checkpoint-re-export table preserves only 8,865/9,922; Stage3 read the latter.
`L1 hits=10,791` (not 11,604), consistent with that rewrite.

No Stage4, R2, replay, Stage3 rerank, or seed repeat was run. The Stage-2
curvature channel is closed for this direction.
