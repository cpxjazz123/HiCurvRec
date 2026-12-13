# Issue #1170 - Stage2 evidence

## Run

- Arm: `TIGER_2018_graphrecip_v62_prefanchor_rq`
- Run ID: `stage2_3727f119348042f7bfb443bf51dbb9a2`
- Status: completed, exit 0; 1000/1000 epochs; single-card warm fork.
- Actual protocol from `logs/training_metrics.jsonl`: `world_size=1`, local batch
  1024, gradient accumulation 4, global 4096, seed 42.
- Source snapshot: `.../src`; `source_digest=96dfa4fc0a04e3dc10cf2ca3f970a31b5162da586cfffbe29f3e42c2de84b568`.

The framework's `completion_receipt.json` still says `world_size=4`; the actual
trainer header and `graphcoord_summary.json` both say `world_size=1` /
`single_card=true`. The discrepancy is recorded here rather than rewriting a
generated receipt.

## Export gate

- Final `item_sids.json` SHA-256: `1aed23ed9ba04d4bb173834d37a7a5dd545b0c708d03bd877161acdf7b3cc833`.
- `STAGE2_MANIFEST.json`: `stage2_changed=0`, G1 `col1=0`, `col2=0`; anchor
  `anchor_mismatches=0`, tail L1/L2 `0/0`, full unique `9,922/9,922`.
- Export recheck from the saved checkpoint: `tokens_match=true`, 0 differing
  items after rewrite; manifest tree/checkpoint/SID bind the run snapshot.
- G2 Jaccard: L1/L2/L3 token distributions `1.0/1.0/1.0`; L3 triple set
  `0.29457743038593065`.
- L3 collision `0.08556742592219313`; levels unique `248/255/256/9`;
  occupancy max buckets `156/251/524`.
- `STAGE2_GATE.json` and `STAGE2_METRICS.json` are the machine records.

## Artifacts

- `results/stage2_RQ-VAE/_runs/stage2_3727f119348042f7bfb443bf51dbb9a2/TIGER_2018_graphrecip_v62_prefanchor_rq/result/`
- `results/stage2_RQ-VAE/TIGER_2018_graphrecip_v62_prefanchor_rq/stage2_metrics/1aed....json`
- `results/research/issue1170/STAGE2_METRICS.json`
- `results/research/issue1170/export_recheck_run.json`
