# Issue #786 contract — full Stage2/3/4 run of K_geo v11 on graphwedge

**INFRA_MODE = FROZEN.** The issue authorizes a run, not infrastructure work. The mechanism,
`model/*.py` and the frozen target are locked at `3d3c8341b6`; no tuning, no second seed, no
ablation (§19g). Frozen references are read, never retrained.

## Locked inputs

| item | value |
|---|---|
| implementation commit | `3d3c8341b6` (`feat(issue785): implement lookup-free K_geo v11 wedge kernel and diagnosis`) |
| tree | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq` |
| frozen target | `results/research/issue785/graphwedge_geokernel_v11_coords.npz` sha256 `ecb222c6…`, digest `8573a153…` |
| kernel | `z = 2.0·s_abs + 0.5·s_global + 0.2·Σ(|c_k|/Σ|c|)(1−r_k)`, `m(z)=clip(−0.2781295757+0.2699537999·z, −4.5139379954, 0.5050986914)`, `g_eff=g·clip(‖c‖/‖c_ref‖,0,1)`, `K=exp(g_eff·m(z))` |
| calibration | `issue572` coords `287502766…`, stats `c4ee4281…`, gain `0.4050936609` |
| Stage2 protocol | 4-rank DDP, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42, KMeans 42 |
| Stage3 protocol | 4-rank DDP, per-rank 1024, global 4096, 150 epochs, seed 42, beam 20, same-run trace |
| judgement gate | hits@10 **strictly > 2,451** (`#501`, `0.09894235427095108`) on the same 24,772 rows |

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | tree equals `3d3c8341b6`, `model/*.py` zero diff, target `ecb222c6…` | `git diff`, `PROVENANCE.json`, snapshot `src/target_identity.json` |
| C2 | Stage2 4-rank/1024/1/4096, 1000 epochs, seed 42; four rank logs; SID SHA, collisions, occupancy, P/N/C, `l1_hard_er`, kernel audit drift | `stage2_metrics.json`, run logs |
| C3 | `sid_quality` gate with exact values; refusal stops | `C3_SID_QUALITY.json` |
| C4 | clean MCP 4-card DDP, 150 epochs, beam 20, same-run trace; checkpoint/binding hashes, predictions, trace, manifest, table, meta, `rank_mismatches=0` | generation logs, `stage4_audit` |
| C5 | Stage4 `PASS`, `archive_ready=true`, `issues=[]`, R2 archive | audit JSON, `R2_UPLOAD.log`, ledger |
| C6 | comparison on the same rows vs `#501 2,451`, v5 `2,541`, v10 `2,428`, v9 `2,415`, `#579 2,610`, `#604 2,611`, base_rq `2,093`, R2 163 `2,550`, R2 123 `2,566`; paired Δ, row swaps, layer first-loss, conditional L2\|L1 and L3\|L2; independent recomputation | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `REPORT.md` |

## Failure semantics

Numeric/implementation defect → stop; any mechanism change invalidates the lock and needs an
issue update. Admission refusal → stop and report. Gate miss → valid negative result, recorded,
never tuned.
