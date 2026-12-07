# Issue #812 run log

Locked implementation SHA `5139c87844d8fb096e01a04b8be9f0e4298372e3`.
Tree `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq/`; target
`results/research/issue810/graphrecip_geokernel_v17_coords.npz` sha256
`87ebc61b76fffb5551e061a99a26367803ef1448c36caca4aa5022c9f3458af8`.

| step | command / entry | result |
|---|---|---|
| C1 lock | `git diff 5139c87844 -- tree`; `cmp model/*.py`; target sha256 | PASS: tree diff 0, model 4/4, target `87ebc61b…` (`C1_LOCK.json`) |
| C2 Stage2 | `stage2_start` `stage2_1892a0282a0542f4ac3dd76bfb46a957` | exit 0, 1000/1000, world 4, per-rank 1024, global 4096, seed 42 |
| C2 metrics | `stage2_metrics.py stage2_1892…` | SID `c6435fdf…`; L1/L2/L3 `0.975307/0.363334/0.045757`; occupancy `[245,256,256]`; `l1_hard_er 18.459163`; P/N `0.105401/0.005710`; kernel drift `0.0` |
| C3 gate | `sid_quality.py <run>/result/item_sids.json` | `allow=true`; collision `0.0457569 < 0.40`; quant error `0.066088`; effective rank `4.77638` |
| C4 Stage3 | `stage3_start`, generation `Dec-07-2026_18-40-38` | finished: world 4, batch 1024/rank (global 4096), 150/150 epochs, seed 42, beam 20, `rank_mismatches=0` |
| C4 result | in-test trace `decode_trace.npz` | **2,120 / 24,772 hits**; Recall@10 `0.0855804941`; NDCG@10 `0.0636004290`; trace sha `db939672…` |
| C5 Stage4 | `stage4_audit` | `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T075054Z.json`) |
| C5 R2 | `upload_stage3.py … --generation Dec-07-2026_18-40-38` | `r2:genrec/420/` (52 files), ledger updated |
| C6 analysis | `analyze_stage3.py`; `replay_reduction.py` | FAIL vs #719 mean `2,234.33` (−114.33); reduction `match=true`; SID-chain `PASS` |

No mechanism edits, no tuning, no second seed. Result is a valid negative experiment.
