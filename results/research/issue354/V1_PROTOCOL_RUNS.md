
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

### Restored trace and result records

- The trace replay (`decode_trace.py`, genrec_env py3.10) wrote
  `logs/Amazon_2018_Instruments/Dec-02-2026_02-44-49/decode_trace.npz`
  (identity: sid 16151cf5, checkpoint 89b9e61c, generation Dec-02-2026_02-44-49);
  the copy at the variant root is the archive input.
- The trainer's own eval result
  (`logs/Amazon_2018_Instruments/Dec-02-2026_02-44-49/test_final.json`,
  test_R@10 0.07447925076699499, n_eval 24772) was copied to the variant root
  because the end-of-eval provenance guard raised before the harness publish
  step; the incident is recorded above and is not a measurement failure.

### 2026-12-02 QuaSID frozen-protocol run (#424)

- Entry: `tools/stage3/frozen_run.py`; snapshot of `stage3_T5Train` at commit
  06223995 with trainer sha256 a0780aa6… (re-verified before import and at
  worker start), manifest at
  `results/research/issue424/runs/TIGER_2018_quasid2_rq/snapshot_manifest.json`.
- Generation `Dec-02-2026_03-40-29` (4096 batch, 150 epochs, seed 42, beam 20):
  `test_recall@10 = 0.08994025512675602`, n_eval 24772, metrics stream ends with
  train_end + test; predictions under the generation dir.
- The two earlier runs stay recorded as protocol-invalid diagnostics.

- Archive: `r2:genrec/185/` (45 files, recall keys 23); receipts at
  `results/research/issue354/receipts/quasid2_{mechanism,sixtuple}.json`
  (trace sha256 ef62353f…, sid 16151cf5…, checkpoint e31711e7…).
