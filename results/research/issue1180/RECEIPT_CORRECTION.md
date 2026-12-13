# #1180 receipt correction (no metric rewrite)

The immutable run `stage2_93bd8c735c2842d68e795cf0799e273f` was launched from
source digest `ed177dd5e0f52aa0276d0fb406dbce475afffb24f7bb7cda4176ac4906c125fa`,
which still contained the **pre-#0a0** export path: it appended a zero L4 column
instead of calling `_extend_collisions`. Its failure is therefore a negative
result for that source snapshot, not evidence against the repaired export path
in `0a0cdde52`.

Corrections to the historical metadata:

- The run was a single-card execution: `[warm fork] stage2 single-card`,
  `world_size=1`, `gradient_accumulation_steps=4`, `global_batch_size=4096`.
  `stage2_completion_receipt.json` shows `world_size=4` because the old receipt
  logic copied the GPU-probe `required` value; that field is historical and is
  not the trainer protocol. The corrected receipt fields are recorded in
  `STAGE2_RESULT.json` and tested in
  `tools/stage2_runtime/tests/test_completion_receipt.py`.
- `stage2_head.json` contains `target_digest=027b...`, which is the
  `T_kappa_sha256`; the target identity digest is `92fd...`. This was the
  old trainer field selection at the time of the run. The current code writes
  `target.digest`; the historical file is retained unchanged as evidence.
- The run's `source_digest` and `train_migrated.log` are retained unchanged;
  no metrics were rewritten.

The negative conclusion remains: the old export path has no L4 extension and
failed the four-code uniqueness gate. No Stage-3 run followed.
