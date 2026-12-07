# Issue #795 contract — full Stage2/3/4 run of K_geo v12 on graphm3

**INFRA_MODE = FROZEN.** Locked implementation `5a0b67b0a4`; mechanism, `model/*.py`, frozen
target and protocol unchanged. No tuning, no second seed, no ablation (§19g).

## Locked inputs

| item | value |
|---|---|
| implementation commit | `5a0b67b0a4` (`feat(issue794): implement curvature-adaptive K_geo v12 on graphm3`) |
| tree | `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v12_rq` |
| frozen target | `results/research/issue794/graphm3_geokernel_v12_coords.npz` sha256 `7a56959f…`, digest `a0955d49…` |
| kernel | `alpha = clip(Σ relu(-c)/Σ|c| / A_ref,0,1)`, `scale=(1-alpha)q50+alpha q25`, `m=(1-alpha)z/(1+|z|)+alpha clip(a+bz,L,H)`, `K=exp(g_eff m)`; `A_ref=0.1418421284`, gain `0.16092168717454267` |
| Stage2 protocol | 4-rank DDP, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans 42 |
| Stage3 protocol | 4-rank DDP, per-rank 1024, global 4096, 150 epochs, seed 42, beam 20, same-run trace |
| judgement gate | hits@10 **strictly > 2,301.33** (`#653` graphm3 baseline mean) on the same 24,772 rows |

## Reference generations (pinned)

| reference | arm | generation | hits |
|---|---|---|---:|
| `baseline_seed_a_653` | `TIGER_2018_graphm3_rq` | `Dec-05-2026_17-12-38` | 2,367 |
| `baseline_seed_b_653` | `TIGER_2018_graphm3_rq` | `Dec-05-2026_17-28-23` | 2,237 |
| `baseline_seed_c_653` | `TIGER_2018_graphm3_rq` | `Dec-05-2026_17-42-58` | 2,300 |
| `stage1_579` | `TIGER_2018_graphm3_riccisigned_v3_rq` | `Dec-04-2026_04-46-16` | 2,366 |
| `v7_763` | `TIGER_2018_graphm3_geokernel_v7_rq` | `Dec-06-2026_21-50-27` | 2,377 |
| `v11_792` | `TIGER_2018_graphm3_geokernel_v11_rq` | `Dec-07-2026_12-38-36` | 2,297 |
| `v5_756` | `TIGER_2018_graphm3_geokernel_v5_rq` | `Dec-06-2026_20-51-09` | 2,296 |
| `base_rq` | `TIGER_2018_base_rq` | `Nov-29-2026_17-30-44` | 2,093 |
| R2 163 | `TIGER_2018_graphcoord_rq` | `Dec-01-2026_15-53-24` | 2,550 |
| R2 123 | `TIGER_2018_beh_rq` | `Nov-29-2026_19-23-18` | 2,566 |

The #653 baseline is a three-seed mean; the paired table reports the delta against each seed
generation and the gate uses the mean value.

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | tree equals `5a0b67b0a4`, `model/*.py` zero diff, target `7a56959f…` | `git diff`, snapshot, sidecar binding |
| C2 | Stage2 4-rank/1024/1/4096, 1000 epochs, seed 42; four rank logs; SID SHA, collisions, occupancy, P/N/C, `l1_hard_er`, kernel drift `0.0` (with `asymmetry=0`) | `stage2_metrics.json`, run logs |
| C3 | `sid_quality` gate exact values; refusal stops | `C3_SID_QUALITY.json` |
| C4 | clean MCP 4-card DDP, 150 epochs, beam 20, same-run trace; checkpoint/binding hashes; predictions/trace/manifest/table/meta; `rank_mismatches=0` | generation logs, `stage4_audit` |
| C5 | Stage4 `PASS`, `archive_ready=true`, `issues=[]`, R2 archive | audit JSON, `R2_UPLOAD.log`, ledger |
| C6 | comparison on the same rows vs the pinned references (including `v11 #792`) plus independent recomputation | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `REPORT.md` |

## Failure semantics

Numeric/implementation defect → stop; any mechanism change invalidates the lock. Admission
refusal → stop and report. Gate miss → valid negative result, recorded, never tuned.
