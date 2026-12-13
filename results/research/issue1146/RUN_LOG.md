# Issue #1146 run log

1. Read issue #1146; authorization GRANTED per owner-agent, step 0.
2. Inspected the frozen Phase 1 `predictions/rank0.jsonl`: 24,772 rows but only
   top-10 slots, so it cannot answer the ceiling. The Stage3 trainer already has
   `GENREC_CAPTURE_TOP20=1`; used it with `NUM_EPOCHS=0` and the frozen
   checkpoint, without editing the protected trainer.
3. Ran `export_candidates.py` on GPU 0, single-GPU inference, deterministic env,
   BF16, beam 20. Exit 0; wall 180.31 s; test 21.0 s; 49 batches; 24,772 rows.
   `test_final` recall@10 = 0.08622638462780559 (2,136 hits).
4. Normalized `candidate_capture/rank0.jsonl` to `export/candidate_dump.jsonl`
   (24,772 rows, 20 slots). SHA-256 `8f475f4a...`.
5. `verify_export.py`: PASS, 0 errors; strict hits@10 = 2,136; row/target
   alignment exact; pins match.
6. `run_ceiling.py`: `CEILING_PASS`; raw headroom 537, beam-only headroom 521;
   both gates true.
7. `pytest results/research/issue1146/tests/test_issue1146.py -q`: 3 passed.
8. No Stage2/SID/Stage3 training; `stage3_completed_epochs=0`; no Stage4,
   replay, or tuning. Candidate dump remains local and git-ignored.
9. Opened follow-up **#1147** for the signed-`F_orth` Borda rerank comparison; no rerank was run here.
