# Issue #774 verdict — directed graphffl K_geo full run

**INFRA_MODE = FROZEN.** Issue #774 authorizes one locked full run; it does not authorize
creating or repairing public Infra. No mechanism code changed; the only tree diff vs the
locked SHA is the declaration-only `target_identity.json` repair recorded in `COMMENT_1.md`.

## Acceptance checklist

| id | requirement | actual | evidence (path:sha256) | verdict |
|---|---|---|---|---|
| C1 | Run from `c61390c0de`; kernel and `model/*.py` byte-identical; target `e2db5b28…` | `git diff c61390c0de -- model/*.py geokernel_ffl.py curvdiff_ffl.py graphcoord.py graphffl.py train_rqvae.py` empty; only `target_identity.json` differs (declaration keys); target sha256 `e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd` re-hashed on disk | `C1_LOCKED_VERSION.json`; `results/research/issue773/graphffl_geokernel_coords.npz` | PASS |
| C2 | Stage2 4-rank DDP, 1000 epochs, seed 42; SID sha, collisions, occupancy, P/N/C, non-null `l1_hard_er`, kernel audit | existing immutable run `stage2_3e15705f89f74534b43ca5f4e30f0794` (exit 0, not re-run): SID `d2e901be…`, collision L1/L2/L3 `0.974400 / 0.267285 / 0.024995`, occupancy `254/256/256`, `l1_hard_er 14.42253179897652`, L1 P/N `0.073712 / 0.005111`, log enrichment `2.426046` bits, kernel mean `0.965694`, enhanced/damped `41.0629% / 58.9370%`, asymmetric edges `135,118`, kernel audit max drift `0.0`; `conditional_g3` recorded `MISSING` (no surviving formula; not filled) | `stage2_metrics.json`:sha256 `ed7b0d4ef88e7333218740b2af5bc03889817c8e56f3135d83ae56fa515a5849`; canonical copy under `results/stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_rq/stage2_metrics/`; four rank lines in the run's `train_migrated.log` | PASS |
| C3 | Existing SID gate `allow=true` with exact values | `allow=true`, `collision 0.024994960693408563 < 0.40`, `quant_error 0.1119` (warning, above 0.035–0.100 diagnostic band), `effective_rank 7.96` (limit 8.0); only collision is a hard gate (CLAUDE.md §89) | `C3_SID_QUALITY.json`:sha256 `6c29a915d3c3b83db265caf86af5d653145b1deb76416db46c9cc29b6b199a2e`; `C3_SID_QUALITY.log` | PASS |
| C4 | Canonical MCP 4-GPU Stage3, per-rank 1024 / global 4096, T5 150 epochs, beam 20, same-run beam; `test_final.json` with archive binding + checkpoint sha; predictions, `decode_trace.npz`, manifest, table, `meta.json`, `rank_mismatches=0` | `stage3_start` dispatch `world_size=4`, `train_batch_per_process=1024`, `global_train_batch=4096`, 150/150 epochs, seed 42, beam 20; `test_final.json` carries `archive_binding`, `archive_binding_sha256`, `stage3_checkpoint_sha256`; generation holds four prediction shards (24,772 rows), `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv`, merge receipt; trace `rank_mismatches=0`; checkpoint sha `c9c6d437…` matches trace manifest | `test_final.json`:sha256 `29011aaf579ec01a35812a69edb82782e75cae451352504eed779349a5702432`; `decode_trace.npz`:sha256 `ef2320acbbd485ee67fcda40a8c0a5b68f2da446c430c0f5a7ad234c80d127e9`; `decode_trace_manifest.json`:sha256 `ac159fdd60767528e7f7d5d36a078f151dda703ae1a1bba1cdb82e8010b1c102`; `decode_trace_table.csv`:sha256 `5f46931bba6375a224aabce1344b60329b6bc98c0ca87fc7d8d71058c312fee8`; `merge_receipt.json`:sha256 `3f578470bb0824faca60e690fdb38091d86aa2c83776b056332ccec85c11735c` | PASS |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive complete | audit counts `PASS=1, INCOMPLETE=0, FAIL=0`, `archive_ready=1`, run `verdict=PASS`, `issues=[]`; R2 upload `r2:genrec/402/`, ledger entry `402` with 52 file checksums, uploader ran `verify_upload(..., require_table=True)` | `results/research/stage4/audits/audit_20261206T132847Z.json`:sha256 `5c6d57849128aaefb0c20ea8c1619bd504afef5c3be087b254b42e69b6e105cb`; `results/research/issue139/r2_ledger.json` key `402`; `R2_UPLOAD.log` | PASS |
| C6 | Recall@10, paired diff and row swaps, L1/L2/L3/full-SID first loss, conditional `L2\|L1` and `L3\|L2`, `er`, per-layer zero-hit share; strictly > 2,279.00; five-motif overview + next steps if passing | **2,437 hits = 0.09837720006458905 > 2,279.00 (+158, +6.93%)**; paired table vs 7 references; first loss `13,686 / 7,503 / 497 / 649`; `L2\|L1 0.3232`, `L3\|L2 0.8613`; `l1_hard_er 14.4225`; zero-hit `0.5525 / 0.8554 / 0.8754 / 0.9016`; five-motif K_geo table and recommendations in `REPORT.md` | `STAGE3_ANALYSIS.json`:sha256 `904ea39206785732c46a7d93e7c9e74d2850e711b674ccaf6553c44d2332ecbb`; `REPLAY_REDUCTION.json` (independent 4-shard reduction, identical recall and 2,437 hits); `REPORT.md` | PASS |

## Headline recomputation

- `test_final.json` reports `test_recall@10 = 0.09837720006458905` over `n_eval = 24,772`
  → 2,437 hits.
- Independent reduction of the four `predictions/rank*.jsonl` shards with
  `tools/iteration/analysis.py::reduce_predictions`: `0.09837720006458905`, 2,437 hits.
- Independent reduction of `decode_trace.npz` (`hit` column): 2,437 hits, `rank_mismatches=0`.
- All three agree. The frozen gate `2,279.00` is the `#700` mean of 2,307 / 2,206 / 2,324.

## Hypothesis update

- H3 (directed non-symmetrised motif + K_geo moves ffl above 2,279) → **SUPPORTED**
  (`STAGE3_ANALYSIS.json`, this generation).
- H4 (direction is not the missing signal) → **REFUTED** by the same measurement; no
  re-open without new evidence or a substantive mechanism change.

## Infra boundary (FROZEN)

- `git diff --quiet 102c45fb7..HEAD -- tools/iteration tools/research/stage2
  tools/research/verification assets/manifest.json stage3_T5Train/train_HG-Rec.py
  stage3_T5Train/sid_beam_search.py CLAUDE.md .agent/skills/complete-open-issue/SKILL.md`
  → empty; worktree status on the same paths → empty.
- Re-measured protected files equal the start snapshot:
  `train_HG-Rec.py` `83618216…`, `sid_beam_search.py` `51a9ae14…`,
  `assets/manifest.json` `cfbd9d9c…`, `CLAUDE.md` `a105c528…`, Skill `82639b46…`.
- No asset was rebuilt; no frozen baseline was retrained; no Infra tool was modified.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** for the mechanism: locked #773 implementation,
   byte-identical in `model/*.py` and the kernel; this issue added no mechanism code.
2. Necessary tests executed — **yes**: #773 receipts (43 unit tests, 4-rank
   `DDP_OK world=4`) are reused as the mechanism evidence; the SID gate, Stage3 and Stage4
   were executed fresh for this issue.
3. Required training completed — **yes**: Stage2 run complete (immutable, exit 0) and
   Stage3 150/150 epochs with persisted metrics, checkpoint and trace.
4. Infra boundary respected — **yes** (see above).
5. Remaining executable acceptance task — **none**.

Result: **COMPLETED** (positive result; 2,437 > 2,279.00).
