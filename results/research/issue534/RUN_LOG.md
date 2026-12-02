# Issue #534 run log — GyroCleanRQ

## Mode
`FROZEN`: mechanism + dedicated tests only; the Euclidean backbone, SID export and
launch path are reused unchanged.

## Candidate
`stage2_RQ-VAE/TIGER_2018_graphm3_gyroclean_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. `model/` is byte-identical to the
baseline; `train_rqvae.py` adds the Gyro-Linear head, the per-part frozen tau and the
curvature bank. `gyroclean.py` reuses the verified #517 `signed_geodesic` with a
per-part tau buffer.

## Inputs verified
| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be...b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05...5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664...15712d` |
| `results/research/issue488/motif_tri_coords.npz` | `25cc820c...70be` |

## Tests
- `python3.9 -m pytest tests -q` → 49 passed.
- Four-rank gloo smoke: `HEAD_MOVED=True CURV_MOVED=True DDP_OK world=4 loss=1.95150995
  head_diff=0 curv_diff=0 tau_diff=0`.
- Machine admission: running through `stage2_start`.

## Dispatch
`stage2_start` → run_id `stage2_84d5a5f6ceb24e1398a0fbad7109d3d7`, worker
3170703, four cards, global batch 4096, contract 1000 epochs.

## Stage3
- Generation `Dec-03-2026_10-31-14`, four ranks, 150 epochs, seed 42, beam 20, same-run
  trace: `test_R@10 = 0.09086872275149362`, hits 2,251; `test_R@5 = 0.0733893`.
- Paired against the frozen references on the same 24,772 rows: graphm3 -217,
  gyrocurv2 -129, r2_163 -299, r2_123 -315.

## Stage4
- `stage4_audit` PASS, `archive_ready = true`, `issues = []`
  (`audit_20261202T234413Z.json`; the first audit failed only on a missing
  `content_digest`/`rule_id` in the Stage2 target record, fixed and re-audited).

## Archive
- `upload_stage3.py` -> `r2:genrec/233/`, 50 files, exit 0; ledger now 248 entries.
