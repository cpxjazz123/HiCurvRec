# Issue #809 contract — K_geo v16 graphrecip full Stage2/3/4 run (locked SHA `fe6a06c261`)

**INFRA_MODE = FROZEN.** Locked implementation `fe6a06c261`; the tree
`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq/`, `geokernel_v16_recip.py`, `model/*.py` and the
frozen target `results/research/issue808/graphrecip_geokernel_v16_coords.npz` (sha256 `b70ebfa1…`) are
not modified. No tuning, no second seed, no ablation, no early stop; Stage2/3 only via
`stage2_start`/`stage3_start`.

## Locked inputs

| item | value |
|---|---|
| implementation commit | `fe6a06c261b242bd6dade5556790fefc17f5cd43` |
| tree | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq` |
| mechanism | gate `1−exp(−max(rho−1,0)²)`; `abs_weight=2(1−gate)`, `lw=0.2+0.8·gate`, `amp=(1−gate)f_bal+gate·tanh(z)`; v14 alpha, v11 envelope |
| target | `results/research/issue808/graphrecip_geokernel_v16_coords.npz`, sha256 `b70ebfa12cdc73354175980a9040c98f4bc36e5ac1a5256b0a09eb8b9bc12577`, digest `9b7ceede…` |
| kernel audit | min 0.5940, q25 0.8007, q50 0.9688, q75 1.3482, max 1.5692, mean 1.0570, enhanced 46.42% |
| Stage2 protocol | 4 GPU, `world_size=4`, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42` |
| Stage3 protocol | clean MCP 4-card, per-rank 1024 / global 4096, T5 150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False`, in-test trace |

## Acceptance mapping (C1–C6)

| id | requirement | evidence |
|---|---|---|
| C1 | tree == `fe6a06c261` (zero diff), `model/*.py` zero diff, target sha == sidecar | zero-file diff; 4/4 identical |
| C2 | Stage2 full run: 4-rank logs, SID SHA-256, collisions, occupancy, P/N/C, `l1_hard_er` non-null, kernel audit drift 0.0 | `stage2_metrics.json`, canonical record, `stage2_metrics.log` |
| C3 | `sid_quality` gate `allow` + exact numbers; refuse stops the chain | `C3_SID_QUALITY.json/.err` |
| C4 | clean Stage3 run: same-run trace, bindings, checkpoint SHA, predictions, trace/manifest/table, `rank_mismatches=0` | generation dir, `STAGE3_ANALYSIS.json` |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive + ledger | Stage4 audit JSON, `R2_UPLOAD.log`, `r2_ledger.json` |
| C6 | comparison on 24,772 rows: hits/Recall@10/NDCG@10; paired deltas vs #719 mean 2,234.33, #729 2,282, v9 #772 2,266, v15 #806 2,165, v14 #803 2,191, v13 #800 2,186, v8 #768 2,163, v7 #766 2,164, base_rq 2,093, R2 163 2,550, R2 123 2,566; first-loss; `L2|L1`; independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `REPORT.md` |

## Failure semantics

Gate `test_R@10` threshold is `> 0.065` (§25) and the comparison gate is the #719 three-run mean
`2,234.33` hits. A negative result is a scientific result: no rerun, no tuning, no seed change.
