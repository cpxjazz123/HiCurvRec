# Issue #778 verdict — graphwedge K_geo v9 full run

**INFRA_MODE = FROZEN.** No mechanism or public Infra file changed between the #777 lock and
this run; the frozen candidate was executed as-is.

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | run from `d9ea39bb56`; kernel/model zero diff; frozen target `7468a2ea…` | `git diff d9ea39bb56 -- model/*.py geokernel_v9_wedge.py zero_diag.py curvdiff_mixed.py train_rqvae.py` empty; target sha256 `7468a2ea…` re-hashed on disk | `git rev-parse`; target file; `PROVENANCE.json` (issue #777) | PASS |
| C2 | Stage2 4-rank DDP, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42, KMeans 42; SID sha, collisions, occupancy, P/N/C, non-null `l1_hard_er`, kernel audit | run `stage2_f6418e1794514f418b4d2eb5c2ba04a0` exit 0 (47s), protocol 4/1024/1/4096/1000/42; SID `0a45851e…`; collision L1/L2/L3 `0.974703 / 0.322213 / 0.031848`; occupancy `251/256/256`; `l1_hard_er 15.858088449473522`; L1 P/N `0.093573 / 0.005901`; enrichment `2.656833` bits; kernel audit max drift `0.0` | `stage2_metrics.json`:sha256 `7270519b…`; canonical copy under `results/stage2_RQ-VAE/<arm>/stage2_metrics/`; four rank lines in `train_migrated.log`; `completion_receipt.json` | PASS |
| C3 | SID gate `allow=true` with exact numbers | `allow=true`, `collision 0.03184841765773028 < 0.40`, `quant_error 0.10891378072451449` (warning), `effective_rank 8.718911034714104` (warning; limit 8.0) | `C3_SID_QUALITY.json` | PASS |
| C4 | canonical MCP 4-GPU Stage3, per-rank 1024 / global 4096, 150 epochs, seed 42, beam 20, same-run trace; `test_final.json` binding fields; predictions/trace/table/manifest; `rank_mismatches=0` | `stage3_start` ddp4, 150/150 epochs, 24,772 rows; `test_final.json` has `archive_binding`, `archive_binding_sha256 c232b2a2…`, `stage3_checkpoint_sha256 4d5e2108…`; predictions 4 shards, `decode_trace.npz`/manifest/table/merge receipt; `rank_mismatches=0` | `test_final.json`:sha256 `a4be9d22…`; `decode_trace.npz`:sha256 `43b3e63f…`; `decode_trace_manifest.json`:sha256 `368c5e28…`; `decode_trace_table.csv`:sha256 `2185f1fd…` | PASS |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive | audit `PASS=1`, `archive_ready=1`, run `verdict=PASS`, `issues=[]`; R2 `r2:genrec/404/`, ledger entry 404 with 52 files, uploader `verify_upload(..., require_table=True)` | `audit_20261206T142501Z.json`:sha256 `ba40821a…`; `r2_ledger.json#404`; `R2_UPLOAD.log` | PASS |
| C6 | Recall@10, paired diffs/swaps, layer first loss, conditionals, `er`, zero-hit shares; strictly `> 2,451` | **2,415 hits = 0.09748910059744874; −36 vs 2,451 (−1.47%)**; paired table vs 10 references; first loss `12,638 / 7,896 / 1,033 / 790`; `L2\|L1 0.3493`, `L3\|L2 0.7563`; `er 15.8581`; zero-hit `0.5102 / 0.8289 / 0.8706 / 0.9025` | `STAGE3_ANALYSIS.json`:sha256 `b10c012c…`; `REPLAY_REDUCTION.json`:sha256 `83796190…`; `REPORT.md` | **FAIL (threshold)** |

## Headline recomputation

- `test_final.json`: `test_recall@10 = 0.09748910059744874`, `n_eval = 24,772` → 2,415 hits.
- Independent four-shard reduction (`tools/iteration/analysis.py::reduce_predictions`):
  `0.09748910059744874`, 2,415 hits.
- `decode_trace.npz` hit column: 2,415 hits, `rank_mismatches=0`.
- All three agree. Gate `2,451` (`#501` Euclidean baseline) is **not met**.

## Hypothesis update

- H7 (v9 moves wedge above 2,451) → **REFUTED** (2,415).
- H8 (v9 at least as good as v5 2,541) → **REFUTED** (2,415; −126 vs v5).
- No re-open is allowed under §19g without a substantive new mechanism, not a rerun.

## Infra boundary (FROZEN)

- No `tools/`, `assets/`, Stage3-trainer, `CLAUDE.md` or Skill change occurred during the run;
  `stage3_trainer_sha256 83618216…` matches the start snapshot.
- No frozen baseline was retrained.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (locked #777 tree, zero diff).
2. Necessary tests executed — **yes**: #777 47-test suite and 4-rank DDP smoke remain the
   mechanism evidence; the SID gate, Stage3 and Stage4 ran fresh here.
3. Required training completed — **yes** (Stage2 1000 epochs, Stage3 150 epochs, artifacts persisted).
4. Infra boundary respected — **yes**.
5. Remaining executable acceptance task — **none**; the recall gate is a measured negative
   result and §19g forbids tuning, a second seed, or a rerun.

Result: **COMPLETED with a negative experimental result (recall gate FAIL, 2,415 ≤ 2,451).**
