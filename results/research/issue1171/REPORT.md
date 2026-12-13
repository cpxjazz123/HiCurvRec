# Issue #1171 - v62 valid-negative review and next-hypothesis gate

## Verdict

`#1170` is `NEGATIVE_VALID` / `V62_PREFIX_LEAK`; v62 is stopped. No rerun,
tuning, threshold change (including the 80% anchor constant), expansion,
Stage3 rerank/postprocess, Stage4 or R2 is permitted.

## Result reconciliation

- Stage2: single card, 1000 epochs, 1024 x 4 = 4096, seed 42; G1 0/0;
  anchor 0/4,281; full four-code unique 9,922/9,922.
- G2 token Jaccard 1/1/1; L3 triple Jaccard 0.294577; L3 collision 0.085567.
- Stage3: 150 epochs, COUNT_ONLY, n_eval 24,772; L1 10,364, L2 3,134,
  L3 2,391, full 1,897.
- Phase-1 baseline: L1 11,604, full 2,136. Correct deltas are
  L1 -1,240, L2 -598, L3 -397, full -239. The earlier v61-based L2/L3
  deltas (+489 / -87) are rejected and replaced by `STAGE3_STATUS.json`'s
  `delta_vs_phase1`.

## Corrections

- `tools/stage2_identity/export_check.py` `--rewrite` now uses the v62
  `extend_anchor_collisions` path; final tool SHA is recorded in
  `TOOL_CHAINS.json`.
- `completion_receipt.json` says world_size=4, but the actual trainer header
  and `graphcoord_summary.json` say world_size=1 / single_card=true. The
  generated receipt is not rewritten; the discrepancy is recorded.
- `KMeans random_state=42` is not persisted in the run metrics or receipt;
  recorded as `NOT_AVAILABLE`.

## v63 gate

A future v63 must remain Stage-2-only and explain how 155 tail L3 target
changes still caused a 1,240 L1 drop, without threshold scanning, retuning or
Stage3 rerank. Per-query attribution requires a pre-authorized dump channel.

## Boundary

No training or evaluation was run in this issue; it is documentation and
receipt correction only. This review tracker is closed; a future v63
hypothesis must open a new issue and clear `V63_GATE.md`.
