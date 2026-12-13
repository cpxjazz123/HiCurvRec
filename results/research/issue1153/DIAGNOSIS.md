# Issue #1153 diagnosis

## Stage2 run

| field | value |
|---|---|
| run_id | `stage2_87a13b832eca4cce953802efa8f08898` |
| status | completed, exit 0 |
| epochs | 1000/1000 |
| protocol | single card, `world_size=1`, per-rank 4096, global 4096, seed 42 |
| direction cosine | -0.505793 (gate `|cos| < 0.9`) |
| last collapse ratio | 0.914736 (gate >= 0.7; no `COLLAPSE`) |
| final raw collision | 0.069341 |
| final SID | 9,922 items x 4 columns |
| checkpoint | `8ab810a6...` |
| archive binding | `0bd95d56...` |
| Stage2 wall | 149.5 s |

Stage2 SID layers (final export): L1 unique 248, L2 unique 5,642, L3 unique
9,230, full 9,922; L3 collision `0.069744`. The layer record is
`results/stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/stage2_metrics/dc17d0...json`.

## L1 freeze finding (blocking for interpretation)

The trainer's own table `item_sids.trainer.json` (`cadd88de...`) matches the
authoritative Phase-1 SID L1 on **9,922/9,922** items. The generic
`export_check` loaded the checkpoint through the tree's plain `model.get_indices`,
which does not execute the v60 frozen-L1 wiring, and rewrote the final table,
preserving only **8,865/9,922** L1 items. `export_manifest.json` records
`original_differing_items=1,057`, `rewritten_from_checkpoint=true`.

Consequence: Stage3 reads the rewritten table, so its L1 prefix is not the frozen
Phase-1 prefix. This is a prefix-freeze violation even though Stage2's training
path and the trainer table were correct. The issue's gate treats a non-11,604 L1
hit count as INVALID/COLLAPSE; the final result must be read with that finding.

## Stage3

COUNT_ONLY 150-epoch run launched from the final SID. Result is recorded in
`STAGE3_RESULT.json` / `STAGE3_RESULT.md`; no decode trace or replay exists.

## Deviation

The issue-locked commit `8b17b75e5d` crashed before epoch 1 on stale
behavior-only log constants. A one-line metadata-only fix was applied and
committed as `bdd0299653`; mechanism math and tests were unchanged. The executed
source snapshot is the immutable `_runs/.../src` tree.
