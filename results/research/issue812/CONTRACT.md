# Issue #812 contract — K_geo v17 graphrecip full Stage2/3/4 run

**INFRA_MODE = FROZEN.** Locked implementation SHA `5139c87844d8fb096e01a04b8be9f0e4298372e3`;
tree `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq/`; frozen target
`results/research/issue810/graphrecip_geokernel_v17_coords.npz` (sha256 `87ebc61b76fffb5551e061a99a26367803ef1448c36caca4aa5022c9f3458af8`).
No mechanism edits, no tuning, no second seed, no ablation.

## Acceptance

| # | Requirement | Evidence |
|---|---|---|
| C1 | Tree matches `5139c87844`; `model/*.py` zero diff vs `graphcoord/TIGER_2018_graphrecip_rq`; target sha256 equals `target_identity.json` | `C1_LOCK.json` |
| C2 | 4-GPU DDP, world 4, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`; four rank logs, SID sha256, L1/L2/L3 collisions, occupancy, P/N/C, non-null `l1_hard_er`, kernel audit `drift=0.0` | `stage2_metrics.json`, `RUN_LOG.md` |
| C3 | Existing `sid_quality` gate: `allow` plus exact values; reject-and-stop on refusal | `C3_SID_QUALITY.json` |
| C4 | Clean MCP 4-rank DDP, per-rank 1024 (global 4096), 150 epochs, seed 42, beam 20; in-test trace only; `rank_mismatches=0`; archive binding/checkpoint/predictions/trace files | `STAGE3_ANALYSIS.json`, generation directory |
| C5 | `stage4_audit` `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 six-piece archive and ledger update | `R2_UPLOAD.log`, audit JSON |
| C6 | Same 24,772-row hits@10/Recall@10/NDCG@10 and paired comparison vs #719 mean 2,234.33, #729 2,282, v9 2,266, v16 2,234, v15 2,165, v14 2,191, v13 2,186, base_rq 2,093, R2 163 2,550, R2 123 2,566; row-level swaps and first-loss diagnostics; independent recomputation | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `REPORT.md` |

## Rule

Single frozen run. Stage3 recall is the verdict; no rerun, no parameter change, no additional seed.
Stage2/3 launch only through `stage2_start` / `stage3_start`; archive only through the existing
`results/research/issue139/upload_stage3.py` path.
