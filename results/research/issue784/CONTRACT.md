# Issue #784 contract — full Stage2/3/4 run of K_geo v10 on graphwedge

**INFRA_MODE = FROZEN.** The issue authorizes a *run*, not infrastructure work: the mechanism,
`model/*.py` and the frozen protocol must not be modified. Baseline reuse: frozen TIGER/euc
references are read, never retrained or re-seeded (§19g).

## Locked inputs

| item | value |
|---|---|
| implementation commit | `f94338f89a` (`feat(issue780): implement lookup-free analytic K_geo v10 wedge kernel`) |
| tree | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq` |
| frozen target | `results/research/issue780/graphwedge_geokernel_v10_coords.npz` sha256 `9909529d…`, content digest `4b8c1b35…` |
| kernel | `z = 2.0·s_abs + 0.5·s_global + 1.0·s_block`, `K = exp(g·m(z))`, `m(z)=P−(P+Q)·sigmoid(−(z−z0)/τ)`, P=0.5/Q=4.0/τ=3.0, no lookup table |
| calibration | `issue572` curvdiff coords `287502766…`, stats `c4ee4281…`; gain `0.40509366` |
| Stage2 protocol | 4-rank DDP, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42 |
| Stage3 protocol | 4-rank DDP, per-rank 1024, global 4096, T5 150 epochs, seed 42, beam 20, same-run step-by-step trace |
| judgement gate | hits@10 **strictly > 2,451** (`#501` baseline_ref, `0.09894235427095108`), same 24,772 rows |

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | implement at `f94338f89a`; core kernel and `model/*.py` unchanged; frozen target `9909529d…` registered | `PROVENANCE.json`, tree hashes vs `f94338f89a`, target identity |
| C2 | Stage2 4-rank/1024/1/4096, 1000 epochs, seed 42, KMeans 42; four rank logs; SID SHA-256, L1/L2/L3 collision, occupancy, P/N/C, `l1_hard_er` non-null, kernel weight audit | `stage2_status` final, `stage2_metrics.json`, run logs |
| C3 | existing admission gate returns `allow=true` with exact values (`collision < 0.4`) | `C3_SID_QUALITY.json`; refuse → stop |
| C4 | clean MCP 4-card DDP `per-rank=1024/global=4096`, 150 epochs, beam 20, same-run trace; `test_final.json` with `archive_binding`/`archive_binding_sha256`/`stage3_checkpoint_sha256`; `predictions/`, `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv`, `meta.json`, `rank_mismatches=0` | generation logs + `stage4_audit` |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`, R2 archive | `stage4_audit` output, R2 ledger |
| C6 | comparison report on the same 24,772 test rows: Recall@10, paired Δ, row swaps, L1/L2/L3/full-SID first loss, conditional L2\|L1 and L3\|L2, `er`, zero-hit shares, against `#501 2,451`, v5 `2,541`, v9 `2,415`, v1 `2,478`, `#739 2,459`, `#604 2,611`, `#579 2,610`, `#647 2,578`, base_rq `2,093`, R2 163 `2,550`, R2 123 `2,566` | `STAGE3_ANALYSIS.json`, `REPORT.md` |

## Failure semantics

Numeric/implementation defect → stop and repair in the tree (a new commit invalidates the lock;
the issue text pins `f94338f89a`, so a mechanism change needs an explicit issue update).
Admission refusal → stop, report, keep the issue OPEN unless the issue authorizes otherwise.
Experiment result below the gate → valid negative result, recorded, not tuned (§19g).

## Prohibited

No tuning, no second seed, no ablation, no mechanism or `model/*.py` modification, no bypass of
the Stage3 collision gate, no private Stage3 copy as evidence.
