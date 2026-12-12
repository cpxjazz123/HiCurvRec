# Issue #1122 report - recip v50 single-card pilot

## Result: NEGATIVE

| metric | v50 | Phase 1 reference |
|---|---:|---:|
| full hits | **1,643** | 2,136 |
| L1 hits | **8,153** | 11,604 |
| L2 hits | 2,503 | - |
| L3 hits | 2,102 | - |
| recall@10 | 0.0663249 | 0.086226 |
| n_eval | 24,772 | 24,772 |

- `L1_first_loss`: 16,619
- `L2_first_loss`: 22,269
- `L3_first_loss`: 22,670
- `L2|L1`: 0.3070036
- `L3|L2`: 0.8397922
- Stage2 collision: `0.0559363032`
- occupancy: L1 `253/167`, L2 `255/295`, L3 `256/131`
- Stage3 `test_recall@10 = 0.0663249`

The issue's main rule is `full > 2,136`; **1,643 <= 2,136**, so this is negative.
The mechanism expectation `L1 > 11,604` also fails. The secondary adoption threshold
`recall@10 > 0.065` is met, but it does not override the issue's primary full-hit
criterion.

## Stage2

Run `stage2_1e9b85fe23754e74823ed5765d59335c` completed exit 0, single card,
1000 epochs, micro-batch 1024 × accumulation 4 = global 4096, seed 42.

- SID SHA: `48e8c3653995cfd93ca10a3abe0628950d14bc294a8097a8548df375f858d0a9`
- target digest: `2bb1a119...`; coverage `0.2068131425`
- checkpoint SHA: `28ae1a1c...`
- export manifest SHA: `e35cca39...`
- archive binding SHA: `db82b288...`
- layer record SHA: `ad6df413...`
- graph loss active epochs 501-1000; final graph weight 0.02

An initial launch `stage2_1b0417647b2246e1bbb2845772e5d884` was stopped at epoch
412 before the frozen graph ramp (epoch 500), after verifying that `graph_loss=0`
was the configured pre-ramp state. It produced no SID/evaluation and is not used.
The only complete run is `stage2_1e9b85fe23754e74823ed5765d59335c`.

## Stage3

- single GPU, 150 epochs, seed 42, beam 20
- `GENREC_COUNT_ONLY=1`; `test_final.json.stage3_count_only=true`
- checkpoint SHA `08ec884a...`
- `stage2_changed=0` (46-file manifest recheck exit 0)
- no Stage4/R2/replay/multi-seed

## Conclusion

The nonzero-mode heat target is valid and curvature-dependent, but its Stage2
SID is behaviorally worse than the frozen Phase 1 target on every layer and full
hits. The negative result is recorded; no tuning or repeat run was performed.
