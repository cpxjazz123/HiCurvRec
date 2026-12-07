# Issue #806 contract — K_geo v15 graphrecip full Stage2/3/4 run (locked SHA `7ef58419ec`)

**INFRA_MODE = FROZEN.** Locked implementation `7ef58419ec`; the tree
`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v15_rq/`, `geokernel_v15_recip.py`, `model/*.py` and the
frozen target `results/research/issue805/graphrecip_geokernel_v15_coords.npz` (sha256 `cb0b1963…`) are
not modified. No tuning, no second seed, no ablation, no early stop; Stage2/3 only via
`stage2_start`/`stage3_start`.

## Locked inputs

| item | value |
|---|---|
| implementation commit | `7ef58419ecc7dfb9dcd9f68720815a59da252c18` |
| tree | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v15_rq` |
| mechanism | signed local weights `c/Σ|c|` with `lw(rho)=0.2+0.8(1−exp(−max(rho−1,0)²))`; v14 `alpha=rho·exp(1−rho)`, median-centred balanced map, v11 asymmetric envelope |
| target | `results/research/issue805/graphrecip_geokernel_v15_coords.npz`, sha256 `cb0b19637ae8c11a7cdb0f579b2547aab51a188e6c0f5bac37301110d153e750`, digest `bf098055…` |
| kernel audit | min 0.6186, q25 0.8211, q50 0.9891, q75 1.1481, max 1.3412, mean 0.9818, enhanced 49.39% |
| Stage2 protocol | 4 GPU, `world_size=4`, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42` |
| Stage3 protocol | clean MCP 4-card, per-rank 1024 / global 4096, T5 150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False`, in-test trace |

## Acceptance mapping (C1–C6)

| id | requirement | evidence |
|---|---|---|
| C1 | tree == `7ef58419ec` (zero diff), `model/*.py` zero diff, target sha == sidecar | zero-file diff; 4/4 identical |
| C2 | Stage2 full run: 4-rank logs, SID SHA-256, collisions, occupancy, P/N/C, `l1_hard_er` non-null, kernel audit drift 0.0 | `stage2_metrics.json`, canonical record, `stage2_metrics.log` |
| C3 | `sid_quality` gate `allow` + exact numbers; refuse stops the chain | `C3_SID_QUALITY.json/.err` |
| C4 | clean Stage3 run: same-run trace, bindings, checkpoint SHA, predictions, trace/manifest/table, `rank_mismatches=0` | generation dir, `STAGE3_ANALYSIS.json` |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive + ledger | Stage4 audit JSON, `R2_UPLOAD.log`, `r2_ledger.json` |
| C6 | comparison on 24,772 rows: hits/Recall@10/NDCG@10; paired deltas vs #719 mean 2,234.33, #729 2,282, v9 #772 2,266, v14 #803 2,191, v13 #800 2,186, v8 #768 2,163, v7 #766 2,164, base_rq 2,093, R2 163 2,550, R2 123 2,566; first-loss; `L2|L1`; independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `REPORT.md` |

## Failure semantics

Gate `test_R@10` threshold is `> 0.065` (§25) and the comparison gate is the #719 three-run mean
`2,234.33` hits. A negative result is a scientific result: no rerun, no tuning, no seed change.
