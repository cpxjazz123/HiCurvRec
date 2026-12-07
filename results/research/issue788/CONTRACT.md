# Issue #788 contract — full Stage2/3/4 run of K_geo v11 on graphm4

**INFRA_MODE = FROZEN.** Locked implementation `db35fd1b89`; mechanism, `model/*.py`, frozen
target and protocol unchanged. No tuning, no second seed, no ablation (§19g).

## Locked inputs

| item | value |
|---|---|
| implementation commit | `db35fd1b89` (`feat(issue787): port the lookup-free K_geo v11 kernel to graphm4`) |
| tree | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v11_rq` |
| frozen target | `results/research/issue787/graphm4_geokernel_v11_coords.npz` sha256 `c56094b4…`, digest `fceb7296…` |
| kernel | `z = 2.0 s_abs + 0.5 s_global + 0.2 Σ(|c|/Σ|c|)(1−r)`, `m(z)=clip(−0.2781295757+0.2699537999 z, −4.5139379954, 0.5050986914)`, `g_eff=g·clip(‖c‖/‖c_ref‖,0,1)`, `K=exp(g_eff·m)`; gain `0.11637523745540235` from #553 |
| Stage2 protocol | 4-rank DDP, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans 42 |
| Stage3 protocol | 4-rank DDP, per-rank 1024, global 4096, 150 epochs, seed 42, beam 20, same-run trace |
| judgement gate | hits@10 **strictly > 2,306** (`#495` graphm4 baseline) on the same 24,772 rows |

## Reference generations (pinned)

| reference | arm | generation | hits |
|---|---|---|---:|
| `baseline_ref_495` | `TIGER_2018_graphm4_rq` | `Dec-02-2026_20-55-21` | 2,306 |
| `stage1_663` | `TIGER_2018_graphm4_overlapdamp_v2_rq` | `Dec-05-2026_19-19-28` | 2,404 |
| `v5_754` | `TIGER_2018_graphm4_geokernel_v5_rq` | `Dec-06-2026_20-23-00` | 2,368 |
| `ref_740` | `TIGER_2018_graphm4_unified_rq` | `Dec-06-2026_17-04-21` | 2,364 |
| extra | `TIGER_2018_graphm4_curvdiff_rq` | `Dec-03-2026_18-13-18` | 2,313 |
| `base_rq` | `TIGER_2018_base_rq` | `Nov-29-2026_17-30-44` | 2,093 |
| R2 163 | `TIGER_2018_graphcoord_rq` | `Dec-01-2026_15-53-24` | 2,550 |
| R2 123 | `TIGER_2018_beh_rq` | `Nov-29-2026_19-23-18` | 2,566 |

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | tree equals `db35fd1b89`, `model/*.py` zero diff, target `c56094b4…` | `git diff`, snapshot, sidecar binding |
| C2 | Stage2 4-rank/1024/1/4096, 1000 epochs, seed 42; four rank logs; SID SHA, collisions, occupancy, P/N/C, `l1_hard_er`, kernel drift `0.0` | `stage2_metrics.json`, run logs |
| C3 | `sid_quality` gate exact values; refusal stops | `C3_SID_QUALITY.json` |
| C4 | clean MCP 4-card DDP, 150 epochs, beam 20, same-run trace; checkpoint/binding hashes; predictions/trace/manifest/table/meta; `rank_mismatches=0` | generation logs, `stage4_audit` |
| C5 | Stage4 `PASS`, `archive_ready=true`, `issues=[]`, R2 archive | audit JSON, `R2_UPLOAD.log`, ledger |
| C6 | comparison on the same rows vs the pinned references plus independent recomputation | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `REPORT.md` |

## Failure semantics

Numeric/implementation defect → stop; any mechanism change invalidates the lock. Admission
refusal → stop and report. Gate miss → valid negative result, recorded, never tuned.
