# Issue #1050 — step 1 and blocker

## Lock
- HEAD `892919f6d6` (no diff since lock in `stage2_RQ-VAE/`, `tools/`, `stage3_T5Train/`).
- `catr.py` 5/5 SHA-256 `344bb4a6137cb54b8eed6baa0b871aec7130e4672d0b1493f44196aefc34716e`.

## Step 1: can Phase 1 traces be reused?
No. All five traces retain only the ten selected items, without scores:

| motif | npz candidate arrays | prediction topk | prediction score fields | `item_rank` max |
|---|---|---|---:|---:|
| m3 | none | 10 | none | 9 |
| ffl | none | 10 | none | 9 |
| wedge | none | 10 | none | 9 |
| m4 | none | 10 | none | 9 |
| recip | none | 10 | none | 9 |

`decode_trace.npz` stores target/rank/beam metadata (`L*_parent_score` describes SID-level beam
scores, not item candidates); `predictions/rank*.jsonl` carries `topk[item, sid_generated,
sid_canonical]` only; `decode_trace_table.csv` has no item-score column. `item_rank` is the target's
rank inside the final top-10, so rank 11–20 is never recorded.

## Step 2: can a trace-capture run produce top-20 without code changes?
No:
- `TOPK_LIST = [5, 10]` (`stage3_T5Train/train_HG-Rec.py:263`); prediction selection uses `max_k=10`.
- `sid_beam_search` returns tokens only (`sid_beam_search.py:169-180`); beam scores are discarded.
- `gpu_selection.select_items` returns selected items plus a fallback mask (`gpu_selection.py:44-55`),
  no scores.
- `sid_prediction_line` has no score field (`train_HG-Rec.py:483-509`).

Capturing top-20 items and their model scores therefore requires changing `stage3_T5Train` (and
possibly `tools`), which #1050 forbids. Per the issue boundary the work stops here and an
infrastructure fix issue is filed: **#1051**.

No Stage2/SID/Stage3/Stage4, replay or seed was run.
