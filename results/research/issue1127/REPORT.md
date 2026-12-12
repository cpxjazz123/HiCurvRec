# Issue #1127 report - recip v52 nested-gate pilot

## Result: NEGATIVE

| metric | v52 | v51b | Phase 1 |
|---|---:|---:|---:|
| full | **1,957** | 1,776 | 2,136 |
| L1 | **10,024** | 9,716 | 11,604 |
| L2 | 2,889 | 2,814 | 3,732 |
| L3 | 2,464 | 2,255 | 2,788 |
| L2|L1 | 0.2882 | 0.2896 | 0.3216 |
| L3|L2 | 0.8529 | 0.8014 | 0.7471 |
| recall@10 | 0.0790005 | 0.0716938 | 0.086226 |
| n_eval | 24,772 | 24,772 | 24,772 |

- first-loss L1/L2/L3: `14,748 / 21,883 / 22,308`
- Stage2 collision `0.0576496674`; occupancy L1 `245/194`, L2 `254/341`, L3 `256/98`
- Stage3 checkpoint `ae597628...`
- Stage2 after Stage3: `changed=0` (manifest exit 0)

Main rule `full > 2,136` fails (`1,957 <= 2,136`); L1 expectation
`> 11,604` fails. v52 improves over v51b (full +181, L1 +308) but remains
below Phase 1. `recall@10 > 0.065` is met but is not the issue's primary rule.

## Stage2
Run `stage2_7cd4913ee97a4e4bbe8a2913bd4ffa78` exit 0, single-card, 1000 epochs,
micro 1024 x accumulation 4 = global 4096, seed 42. Target digest
`0b1c9092...`; SID `31ef8966...`; checkpoint `b17e74ed...`; binding
`ade4db7a...`.

## Stage3
Single GPU, 150 epochs, beam 20, `GENREC_COUNT_ONLY=1`; no trace/predictions.
`full-SID first-loss` and per-layer zero-hit fraction are not emitted by
COUNT_ONLY and are marked `NOT_AVAILABLE`.

## Conclusion
Nested targets improve the negative trajectory but do not clear the primary
criterion. No tuning or repeat run.
