# Issue #797 contract — K_geo v13 graphm3 full Stage2/3/4 run (locked SHA `dccc6ffd58`)

**INFRA_MODE = FROZEN.** Locked implementation `dccc6ffd58`; the tree
`stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v13_rq/`, `geokernel_v13_m3.py`, `model/*.py` and the frozen
target `results/research/issue796/graphm3_geokernel_v13_coords.npz` (sha256 `d9ae3212…`) are not modified.
No tuning, no second seed, no ablation, no early stop; Stage2/3 only via `stage2_start`/`stage3_start`
(`launcher.launch`, ports 50202/50201 semantics).

## Locked inputs

| item | value |
|---|---|
| implementation commit | `dccc6ffd58a03147681d551a620bc14a1bf15a87` |
| tree | `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v13_rq` |
| mechanism | `geokernel_v13_m3.py`: `z = 2.0 s_abs + 0.5 s_global + 0.2 s_local`; `f_bal = cap·u/(cap+|u|)`, `u = z/((q75−q25)/1.349)`, `cap = g_wedge/g = 2.51733`; `alpha=1` = v11 affine map |
| target | `results/research/issue796/graphm3_geokernel_v13_coords.npz`, sha256 `d9ae32121a5c3a216bda28270c1bbbc49ea0c654538dfc9850db1929f480b861`, digest `48e43734…` |
| kernel audit (frozen calibration) | min 0.6975, q25 0.9012, q50 0.9909, q75 1.0670, max 1.1653, mean 0.9812, std 0.0980 |
| Stage2 protocol | 4 GPU, `world_size=4`, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42` |
| Stage3 protocol | clean MCP 4-card, per-rank 1024 / global 4096, T5 150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False`, in-test trace |

## Acceptance mapping (C1–C6)

| id | requirement | evidence |
|---|---|---|
| C1 | tree == `dccc6ffd58` (zero diff), `model/*.py` zero diff vs `graphcoord/TIGER_2018_graphm3_rq`, target sha == sidecar | `C1_LOCK.json`, this contract |
| C2 | Stage2 full run: 4-rank logs, SID SHA-256, L1/L2/L3 collision, occupancy, P/N/C, `l1_hard_er` non-null, kernel audit drift 0.0 | `stage2_metrics.json`, canonical `results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid_sha256>.json`, `stage2_metrics.log` |
| C3 | `sid_quality` gate `allow` + exact numbers; refuse stops the chain | `C3_SID_QUALITY.json/.err` |
| C4 | clean Stage3 run: same-run step trace, `archive_binding(_sha256)`, `stage3_checkpoint_sha256`, predictions, `decode_trace.npz`/manifest/table, `rank_mismatches=0` | generation dir under `results/stage3_T5Train/<ARM>/logs/Amazon_2018_Instruments/`, `STAGE3_ANALYSIS.json` |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive + ledger | `results/research/stage4/audits/audit_*.json`, `R2_UPLOAD.log`, `results/research/issue139/r2_ledger.json` |
| C6 | comparison report: hits@10/Recall@10/NDCG@10 on 24,772 rows; paired deltas vs #653 mean 2,301.33, #579 2,366, v7 #763 2,377, v12 #795 2,187, v11 #792 2,297, v5 #756 2,296, base_rq 2,093, R2 163 2,550, R2 123 2,566; row-level swaps; first-loss L1/L2/L3/full; `L2|L1`; independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `REPORT.md` |

## Failure semantics

Gate `test_R@10` threshold is `> 0.065` (§25) and the comparison gate is the #653 three-seed mean
`2,301.33` hits. A negative result is a scientific result: no rerun, no tuning, no seed change.
