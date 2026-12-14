# Issue #1186 - v63 CLCS single-card full-chain result

## Stage 2

- Candidate: `TIGER_2018_graphrecip_v63_clcs_rq`
- Run: `stage2_5b32a2d0d3914cbd89fca98af92ab7ba`
- 1,000 epochs, single visible GPU, `world_size=1`, grad accumulation 4,
  global batch 4096, seed 42.
- 4-code SID: **9,922 / 9,922 unique**, G1 `0 / 9,922`; SID SHA-256
  `88040b2e9e31ff5e38a581778083b85c826acaeec375b9f056c2d32285d1114e`.
- Stage-2 raw code collision `0.476819`; exported L1/L2/L3 unique
  `248 / 255 / 247`; L3 collision `0.188067`; L4 collision `0`.
- No prefix drift; G2-G4 gate and `stage2_changed=0`.

## Stage 3

- Run: `results/stage3_T5Train/TIGER_2018_graphrecip_v63_clcs_rq/logs/Amazon_2018_Instruments/Dec-14-2026_10-58-08`
- 150 epochs, seed 42, beam 20, count-only, single GPU.
- `n_eval=24,772`

| metric | value |
|---|---:|
| L1 hits | 9,420 |
| L2 hits | 2,716 |
| L3 hits | 2,572 |
| full hits | **1,621** |
| L1 first-loss | 15,352 |
| L2 first-loss | 22,056 |
| L3 first-loss | 22,200 |
| L2 given L1 | 0.288323 |
| L3 given L2 | 0.946981 |
| Recall@5 | 0.0540933 |
| Recall@10 | **0.0654368** |
| NDCG@5 | 0.0474873 |
| NDCG@10 | 0.0511245 |

## Verdict

`NEGATIVE_VALID`. The gate requires `L1 >= 11,604` and `full > 2,136`;
the observed values are `L1=9,420` and `full=1,621` (delta `-515` vs Phase-1
full `2,136`). Recall@10 is `0.0654368`, just above the nominal 0.065 adoption
line, but the pre-registered stage-A gate fails, so v63 is stopped.

## Non-tuning next hypothesis

The L1 prefix is the bottleneck: full hits are only 1,621 while L2/L3 conditional
retention is 0.288/0.947. The next version should restore L1 capacity/assignment
before suffix permutation (capacity-aware L1 split) rather than tune weights,
thresholds or seeds.

## Boundary

No Stage4, R2, replay, rerank or postprocess. Stage3 count-only.
