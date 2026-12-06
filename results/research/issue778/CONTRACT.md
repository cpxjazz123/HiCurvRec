# Issue #778 contract — graphwedge K_geo v9 full run (Stage2/3/4)

**INFRA_MODE = FROZEN.** The issue authorizes one locked run of the #777 tree; it does not
authorize creating or repairing public Infra. No mechanism code may change.

## Locked inputs

- Implementation SHA `d9ea39bb56` (evidence close-out `9aeb451d7e`); candidate
  `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq`.
- Kernel/model byte-identical to the lock; zero-curvature branch delegates to
  `graphwedge.build_arrays`; v9 formula and stable SVD unchanged.
- Frozen target `results/research/issue777/graphwedge_geokernel_v9_coords.npz`,
  sha256 `7468a2ea547174cdfffa2ed5a07006f41a11bcd1707c34c1bec631f42387a3a2`,
  content digest `d146d154…`, 9,913 valid, kernel `[0.6674494, 1.4158657]`.
- Calibration `issue572` wedge curvdiff; `c = [-0.3187145, 0.6222178, 0.6609480, 0.6450862]`,
  `g = 0.40509366`.

## Acceptance contract

| id | requirement | judgement |
|---|---|---|
| C1 | run from `d9ea39bb56`, kernel/model zero diff, frozen target registered | git diff empty + target sha |
| C2 | Stage2 4-rank DDP, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42, KMeans 42; four rank logs; SID sha, collisions, occupancy, P/N/C, non-null `l1_hard_er`, kernel audit | machine logs + canonical metrics |
| C3 | existing SID gate `allow=true` with exact values | sid_quality output |
| C4 | canonical MCP 4-GPU Stage3, per-rank 1024 / global 4096, T5 150 epochs, seed 42, beam 20, same-run trace; `test_final.json` with archive binding + checkpoint sha; predictions/trace/table/manifest/meta; `rank_mismatches=0` | `stage3_start` + generation artifacts |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`, R2 archive complete | audit report + ledger |
| C6 | same 24,772 test rows: Recall@10, paired diffs/swaps, layer first loss, conditionals, `er`, zero-hit shares; strictly `> 2,451` (Euclidean baseline #501 `0.09894235427095108`) | recomputed from predictions + decode trace |

## Failure semantics

No tuning, no second seed, no ablation, no re-run of the same mechanism. Implementation/numeric
failure → repair inside the authorized range and rerun the affected stage. A correct run with
hits ≤ 2,451 is a valid negative result and closes as COMPLETED without parameter changes.
