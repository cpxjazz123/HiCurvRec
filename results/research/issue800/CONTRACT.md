# Issue #800 contract — K_geo v13 graphrecip full Stage2/3/4 run (locked SHA `4d8bf350b0`)

**INFRA_MODE = FROZEN.** Locked implementation `4d8bf350b0`; the tree
`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v13_rq/`, `geokernel_v13_recip.py`, `model/*.py` and the
frozen target `results/research/issue799/graphrecip_geokernel_v13_coords.npz` (sha256 `0cdccbb0…`) are
not modified. No tuning, no second seed, no ablation, no early stop; Stage2/3 only via
`stage2_start`/`stage3_start` (`launcher.launch`).

## Locked inputs

| item | value |
|---|---|
| implementation commit | `4d8bf350b05ea623c65a6491e425228f7b90b30f` |
| tree | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v13_rq` |
| mechanism | `geokernel_v13_recip.py`: `z = 2.0 s_abs + 0.5 s_global + 0.2 s_local`; `f_bal = cap·u/(cap+|u|)`, `u = z/((q75−q25)/1.349)`, `cap = g_wedge/g = 0.86507`; `alpha = 1` at the frozen calibration (v11 affine map) |
| target | `results/research/issue799/graphrecip_geokernel_v13_coords.npz`, sha256 `0cdccbb0e0cc82b9b3b6de729a1deb8358db34b680cb18080a5c83891e45a4d8`, digest `1147c0ff…` |
| kernel audit (frozen calibration) | min 0.1401, q25 0.6166, q50 0.7771, q75 0.8669, max 1.2291, mean 0.7194, damped 98.07% |
| Stage2 protocol | 4 GPU, `world_size=4`, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42` |
| Stage3 protocol | clean MCP 4-card, per-rank 1024 / global 4096, T5 150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False`, in-test trace |

## Acceptance mapping (C1–C6)

| id | requirement | evidence |
|---|---|---|
| C1 | tree == `4d8bf350b0` (zero diff), `model/*.py` zero diff, target sha == sidecar | zero-file diff; 4/4 identical; sidecar hash equal |
| C2 | Stage2 full run: 4-rank logs, SID SHA-256, L1/L2/L3 collision, occupancy, P/N/C, `l1_hard_er` non-null, kernel audit drift 0.0 | `stage2_metrics.json`, canonical `results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid_sha256>.json`, `stage2_metrics.log` |
| C3 | `sid_quality` gate `allow` + exact numbers; refuse stops the chain | `C3_SID_QUALITY.json/.err` |
| C4 | clean Stage3 run: same-run step trace, `archive_binding(_sha256)`, `stage3_checkpoint_sha256`, predictions, `decode_trace.npz`/manifest/table, `rank_mismatches=0` | generation dir, `STAGE3_ANALYSIS.json` |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive + ledger | `results/research/stage4/audits/audit_20261207T040639Z.json`, `R2_UPLOAD.log`, `r2_ledger.json` |
| C6 | comparison report on 24,772 rows: hits/Recall@10/NDCG@10; paired deltas vs #719 mean 2,234.33, #729 2,282, v9 #772 2,266, v8 #768 2,163, v7 #766 2,164, base_rq 2,093, R2 163 2,550, R2 123 2,566; first-loss; `L2|L1`; independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `REPORT.md` |

## Failure semantics

Gate `test_R@10` threshold is `> 0.065` (§25) and the comparison gate is the #719 three-run mean
`2,234.33` hits. A negative result is a scientific result: no rerun, no tuning, no seed change.
