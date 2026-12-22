# Issue #1210 follow-up — Stage4 T5 training result

Run requested after accepted SID candidate `TIGER_2018_base_cbkrevive_rq`.

## Execution

- MCP tool: `stage4_start` (reloaded server `tools/stage4/server.py`), `expected_sha=f4092da41ff55b6045d484e386cdaf1a109265f7`.
- Preconditions verified: `issue1209.v1` gate PASS (`sid_sha256=1c5934c7...`, checkpoint `2b1bcf6b...`), archive binding `908aba43...`, manual §63 layer record present.
- Run: `results/stage3_T5Train/TIGER_2018_base_cbkrevive_rq/logs/Amazon_2018_Instruments/Dec-22-2026_13-53-33`
- Protocol: 4-card DDP, 150 epochs, seed 42, deterministic, `NO_EVAL=true`, `SKIP_TEST=false`, `COMPILE=false`, dynamic vocab 807 / EOS 806, trainer sha `cb616c1f...`.
- Status: **finished**, exit 0, 150/150 epochs, no error markers; trainer wall time `864.756s` (~14.4 min).

## Frozen-protocol metrics

| Metric | Original TIGER baseline | Candidate `TIGER_2018_base_cbkrevive_rq` | Δ |
|---|---:|---:|---:|
| R@5 | 0.076498 | 0.070685 | -0.5813pp |
| R@10 | **0.094663** | **0.086347** | **-0.8316pp** |
| NDCG@5 | 0.064607 | 0.060303 | -0.4304pp |
| NDCG@10 | 0.070484 | 0.065356 | -0.5128pp |

Layer hits: L1 9478 vs baseline 15389; L2 3257 vs 4655; L3 2856 vs 3181; full 2139 vs 2345. Conditional L3|L2 is 0.8769 vs 0.6834, but L1 hit rate fell (L1 first-loss 15294 vs 9383), consistent with the candidate's more uniform L1 occupancy changing coarse-prefix sharing.

## Outcome interpretation

The candidate satisfies the #1209 SID hard gate (`overall_collapse=0.069240`, all layers 256/256) but its Stage4 test R@10 is **0.086347**, below the frozen TIGER baseline `0.094663` and below the uniform-fusion reference `0.101122`. This is a real negative downstream result; no post-hoc tuning or additional seed was run. Stage4 checkpoint `80a5d913...`, test_final, metrics and logs are preserved under `results/research/issue1210/stage4/`.
