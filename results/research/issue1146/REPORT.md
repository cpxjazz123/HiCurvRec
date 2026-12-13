# Issue #1146 - beam-20 candidate export and zero-training ceiling

**Status: PASS - `CEILING_PASS`.** No Stage2/SID/Stage3 training, no Stage4,
no replay, no threshold scan, no target/SID change.

## Frozen inputs

| item | value |
|---|---|
| graph | `assets/behavior_graph_2018/forward.npz`, SHA `775f99b7...` |
| Phase 1 Stage3 checkpoint | `.../Dec-10-2026_05-53-27/HG_Rec_best.pth`, SHA `e9d01a7f...` |
| Phase 1 SID | `_runs/stage2_e470.../result/item_sids.json`, SHA `221404d6...` |
| queries / beam | 24,772 / 20 |
| Phase 1 hits@10 | 2,136 |

## Export

- Harness: `export_candidates.py`; it imports the frozen `stage3_T5Train/train_HG-Rec.py`
  without editing it and calls `main()` in inference-only mode.
- Command: `GENREC_SINGLE_GPU=1 GENREC_DETERMINISTIC=1 GENREC_CAPTURE_TOP20=1
  CUDA_VISIBLE_DEVICES=0 python3.10 results/research/issue1146/export_candidates.py`
- `NUM_EPOCHS=0`; `TEST_ONLY_CKPT` pinned; `GENREC_COUNT_ONLY` absent;
  `SID_PREDICTION_DUMP=False`; `RECORD_DECODE_TRACE=False`.
- Wall: **180.31 s**; test shard **21.0 s** for 24,772 queries; 49 inference batches.
- The trainer writes 20 slots per row. When beam survivors are fewer than 20,
  the remaining slots are deterministic fallback items with `score=null`
  (12,743 rows have at least one such slot). They are not beam candidates.

## Self-checks (`EXPORT_CHECK.json`, status PASS)

| check | result |
|---|---|
| rows / candidates | 24,772 / 20 each |
| `hits@10` from dump | **2,136** exactly |
| row-target alignment vs Phase 1 `predictions/rank0.jsonl` | 24,772/24,772 exact `global_row` + `target_item` |
| `sid_sha256` | `221404d6...` |
| `stage3_checkpoint_sha256` | `e9d01a7f...` |
| `candidate_dump_sha256` | `8f475f4a...` |
| `test_final` | `fdbd8219...` |

## Ceiling (`CEILING.json`)

| metric | all 20 slots | genuine beam slots only |
|---|---:|---:|
| hits@10 | 2,136 | 2,136 |
| hits@20 | 2,673 | **2,657** |
| headroom | 537 | **521** |
| recall@20 | 0.10790 | 0.10726 |

Gate: `headroom >= 300` and `hits@20 > 2,136` -> **true on both
definitions**. The stricter beam-only count is the reported gate; the raw
count is retained for transparency. Conclusion: `CEILING_PASS`; rerank
comparison is authorized by the issue's conditional branch. A separate issue
must carry the signed-`F_orth` Borda rerank contract; this issue does not run it.

## Artifacts

- `export_candidates.py`, `build_dump.py`, `verify_export.py`, `run_ceiling.py`
- `AUTHORIZATION.json` (GRANTED, `owner-agent`)
- `EXPORT_CHECK.json`, `CEILING.json`
- `tests/test_issue1146.py` (**3 passed**)
- Candidate dump and raw export logs are local, ignored by git; their SHA-256
  values above are the durable identity.
