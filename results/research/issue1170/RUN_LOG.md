# Issue #1170 run log

## Stage 2

```bash
mcp__stage2_start --source-dir TIGER_2018_graphrecip_v62_prefanchor_rq
# run_id stage2_3727f119348042f7bfb443bf51dbb9a2
# completed exit 0; 1000/1000 epochs; actual world_size=1
```

Actual single-card header in `logs/training_metrics.jsonl`: `world_size=1`,
`local_batch_size=1024`, `gradient_accumulation_steps=4`,
`global_batch_size=4096`, `seed=42`.

## Export repair and recheck

```bash
python -m tools.stage2_identity.export_check \
  --sid .../result/item_sids.json \
  --tree .../src --rewrite --print-json
# tokens_match=true; manifest now binds the immutable src snapshot
```

## Stage 3

```bash
mcp__stage3_start --item-sids .../result/item_sids.json
# first parent hung in the warm-daemon launch; stopped and restarted
# restarted single-GPU run pid 560085
```
