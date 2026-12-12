# Issue #1125 report - recip v51b symmetric zero-mode pilot

## Result: NEGATIVE

| metric | v51b | Phase 1 |
|---|---:|---:|
| full hits | **1,776** | 2,136 |
| L1 hits | **9,716** | 11,604 |
| L2 hits | 2,814 | - |
| L3 hits | 2,255 | - |
| recall@10 | 0.0716938 | 0.086226 |
| n_eval | 24,772 | 24,772 |

- L1 first-loss: 15,056
- L2 first-loss: 21,958
- L3 first-loss: 22,517
- `L2|L1 = 0.2896254`
- `L3|L2 = 0.8013504`
- Stage2 collision: `0.0450514009`
- occupancy: L1 `253/148`, L2 `256/223`, L3 `256/125`
- Stage3 checkpoint: `561aa6ce...`

Main rule `full > 2,136` fails (`1,776 <= 2,136`); mechanism expectation
L1 `> 11,604` also fails. `recall@10 = 0.0716938` is above the secondary
`0.065` threshold but does not override the issue's primary full-hit rule.

## Stage2

Run `stage2_e29585675ae6472089cd03fa7d286b8d` completed exit 0, single-card,
1000 epochs, micro 1024 x accumulation 4 = global 4096, seed 42.

- source digest `71b50222...`; target digest `4e7792ee...`
- SID SHA `61c5665849b6d5024be1c6bb27f69b72222e9b11e548fa25fca655a421628dea`
- checkpoint SHA `f3bd6a94...`; archive binding `336e29a8...`
- layer record `ad2a0fb9...`; graph ramp active 501-1000

Stage2 was not modified after Stage3: 45-file manifest check exit 0
(`stage2_changed=0`).

## Stage3

Single GPU, 150 epochs, seed 42, beam 20, `GENREC_COUNT_ONLY=1`;
`test_final.stage3_count_only=true`; no trace/predictions.
No Stage4/R2/replay/multi-seed.

## Not available

COUNT_ONLY output has no full-SID first-loss field and no per-layer zero-hit
fraction; those are marked `NOT_AVAILABLE` rather than fabricated.

## Conclusion

The symmetric zero-mode anchor improves over v50 (1,643 -> 1,776 full,
8,153 -> 9,716 L1) but remains below Phase 1 on every layer. Negative result is
final; no tuning or repeat seed.
