#1050 **blocked at step 1**; step 2 is not reachable without changing frozen Stage3 code.

- Lock verified: HEAD `892919f6d6`; `catr.py` 5/5 `344bb4a6…`; no diff in `stage2_RQ-VAE/`, `tools/`, `stage3_T5Train/`.
- All five Phase 1 traces were checked: `decode_trace.npz` has no candidate item/score arrays, `predictions/rank*.jsonl` keeps exactly 10 items with `{item, sid_generated, sid_canonical}` and no score, `decode_trace_table.csv` has no item-score column, `item_rank` max = 9. Top-20 and rank 11–20 are unrecoverable.
- A trace-capture run cannot produce them either without code changes: `TOPK_LIST=[5,10]`; `sid_beam_search` returns tokens only; `gpu_selection` returns items only; `sid_prediction_line` has no score. Capturing top-20 items + scores requires modifying `stage3_T5Train` (and likely `tools`), which this issue forbids.
- Filed infrastructure fix **#1051** for an opt-in Stage3 capture surface (top-20 items + model scores, default archive contract unchanged) with the §101 protected-surface tests, then one baseline trace-capture run per motif whose `test_final.json` must match Phase 1 exactly.
- No Stage2/SID/Stage3/Stage4, replay, multi-seed or model/target/SID change. Evidence `results/research/issue1050/`. #1050 stays OPEN pending #1051.
