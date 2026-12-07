# Issue #803 contract — K_geo v14 graphrecip full Stage2/3/4 run (locked SHA `270694c8e3`)

**INFRA_MODE = FROZEN.** Locked implementation `270694c8e3`; the tree
`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v14_rq/`, `geokernel_v14_recip.py`, `model/*.py` and the
frozen target `results/research/issue802/graphrecip_geokernel_v14_coords.npz` (sha256 `61032662…`) are
not modified. No tuning, no second seed, no ablation, no early stop; Stage2/3 only via
`stage2_start`/`stage3_start`.

## Locked inputs

| item | value |
|---|---|
| implementation commit | `270694c8e311b59448ad7a648e51eac8bff1683d` |
| tree | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v14_rq` |
| mechanism | `alpha = rho·exp(1−rho)`, `rho = negative_mass/A_ref` (0.07502 at recip); balanced branch on median-centred score; asymmetric branch on raw score; `K = exp(g_eff m)` |
| target | `results/research/issue802/graphrecip_geokernel_v14_coords.npz`, sha256 `6103266258744e2c48e6dbe353f3844a89a2555a1154afe9bbe52e9bcb2a1eeb`, digest `3a2289a1…` |
| kernel audit | min 0.6391, q25 0.8033, q50 0.9875, q75 1.1278, max 1.3081, mean 0.9652, enhanced 49.02% |
| Stage2 protocol | 4 GPU, `world_size=4`, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42` |
| Stage3 protocol | clean MCP 4-card, per-rank 1024 / global 4096, T5 150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False`, in-test trace |

## Acceptance mapping (C1–C6)

| id | requirement | evidence |
|---|---|---|
| C1 | tree == `270694c8e3` (zero diff), `model/*.py` zero diff, target sha == sidecar | zero-file diff; 4/4 identical; sidecar hash equal |
| C2 | Stage2 full run: 4-rank logs, SID SHA-256, L1/L2/L3 collision, occupancy, P/N/C, `l1_hard_er` non-null, kernel audit drift 0.0 | `stage2_metrics.json`, canonical `results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid_sha256>.json`, `stage2_metrics.log` |
| C3 | `sid_quality` gate `allow` + exact numbers; refuse stops the chain | `C3_SID_QUALITY.json/.err` |
| C4 | clean Stage3 run: same-run step trace, bindings, checkpoint SHA, predictions, trace/manifest/table, `rank_mismatches=0` | generation dir, `STAGE3_ANALYSIS.json` |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive + ledger | `results/research/stage4/audits/audit_20261207T044918Z.json`, `R2_UPLOAD.log`, `r2_ledger.json` |
| C6 | comparison on 24,772 rows: hits/Recall@10/NDCG@10; paired deltas vs #719 mean 2,234.33, #729 2,282, v9 #772 2,266, v13 #800 2,186, v8 #768 2,163, v7 #766 2,164, base_rq 2,093, R2 163 2,550, R2 123 2,566; first-loss; `L2|L1`; independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `REPORT.md` |

## Failure semantics

Gate `test_R@10` threshold is `> 0.065` (§25) and the comparison gate is the #719 three-run mean
`2,234.33` hits. A negative result is a scientific result: no rerun, no tuning, no seed change.
