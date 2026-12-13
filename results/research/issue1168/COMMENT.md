## #1168 repair complete (no training)

- `tools/stage2_identity/export_check.py` now discovers `v62_export.py`; a
  v62 tree without an adapter raises instead of falling back to plain
  `get_indices`.
- `v62_export.py` provides `ExportRQVAE`, `validate_manifest`, and an optional
  `anchor_mask` in `write_manifest`.
- `MODULE_CHECKS.json`/`source_hashes.txt`: 38/38 real files, `sha256sum -c`
  pass, zero phantom paths; target `.npz` and logs are committed.
- `moved_fraction` unified: full table `155/9922 = 0.0156218504`, tail
  `155/5641 = 0.0274773976`; offline check uses `item_sids.json`.
- Zero-flow tests now cover `eta=0`, all `kappa=0`, all `kappa=c` on the complete
  four-column SID including L4.
- `test_graphrecip.py` now skips on absent host assets.
- Candidate `97 passed`; Stage2 identity `18 passed`; no Stage2/SID/Stage3/
  Stage4/R2 or rerank was run.
