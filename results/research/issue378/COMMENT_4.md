## Stage2 finished — occupancy preserved, SID gate passed

- run_id `stage2_82f2172425bb4360aff57c47d723b570`, arm `TIGER_2018_graphcoord_rq`, 1000 epochs, seed 42, **single card** (`world_size=1`, global batch 4096), 98.1 s wall.
- Final target: `results/research/issue378/graph_coords.npz`, sha256 `a386926a…`, digest `3b77e7b0…`, coverage 0.999093 (9 isolated, 9,913 valid).
- Auxiliary term: `graph_weight` 0 at epoch 500, 0.02 at epoch 1000; per-batch valid rows 3,297.33; graph loss (weighted) 0.003594 at epoch 1000.
- SID: `.../result/item_sids.json`, sha256 `822d86f83b8422f12b910519ffd38dfbdc0f2121eeacb1b7b4e3139602ba2a55`; export check re-exported from the checkpoint (`export_manifest.json`: 78 trainer items rewritten, final tokens match).
- Occupancy: L1/L2/L3 = **125 / 254 / 256**; max buckets 494 / 113 / 68; triple collision **0.065914** (raw triples 9,268/9,922).
- Layered record (CLAUDE.md §63): `results/stage2_RQ-VAE/TIGER_2018_graphcoord_rq/stage2_metrics/822d86f83b8422f12b910519ffd38dfbdc0f2121eeacb1b7b4e3139602ba2a55.json`; L1 hard ER 8.8635, L2 prefixes 5,089, L3 triples 9,265, L3 collision 0.066216, refinement gain 1.4061 bits.
- Stage3 quality gate: collision 0.0662 < 0.40, quant error 0.0682, effective rank 5.43; allowed without waiver.

Relative to the diagnosis: fine occupancy is restored (L2 254, L3 256 vs R2 159's 112/245 and #376's 69/87) while L1 is 125 (between R2 159's 23 and beh's 172). The Stage3 R@10 is now the deciding measurement.
