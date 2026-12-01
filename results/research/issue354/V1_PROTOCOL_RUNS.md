
## 2026-12-02 QuaSID (#419/#422) Stage3 provenance incident

- First launch (02:10) ran to epoch 150 and was voided at the end: the guard
  `_stage2_input_provenance / trainer_sha256` fired because #421/#423 rewrote
  `train_HG-Rec.py` during the run (commits 9956a50d, eb7aadb7).
- Second launch (02:40, trainer `e74bb07d`) trained 150 epochs, completed the
  test reduction (shards written, `test_recall@10 = 0.07447925076699499`,
  n_eval 24772, recorded in
  `logs/Amazon_2018_Instruments/Dec-02-2026_02-44-49/test_final.json` and the
  decode-trace manifest with `trainer_sha256 = e74bb07d…`), but the end-of-eval
  provenance guard still raised. The external provenance inputs (SID sha
  16151cf5…, checkpoint sha e31711e7…, export manifest, archive binding) are
  unchanged since 02:10–02:11; the failure is recorded as an infrastructure
  defect to rework, not as a Stage3 measurement failure.
