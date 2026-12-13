## #1168 repair complete

- D1: shared exporter discovers `v62_export`, refuses missing adapters, and
  provides `ExportRQVAE` / `validate_manifest`; 3 regression tests pass.
- D2: real target `.npz` + six logs are committed; `MODULE_CHECKS` and
  `source_hashes` cover 36 existing files with zero phantom hashes.
- D3: `moved_fraction=0.015621850433` and tail
  `0.027477397625`; target content digest and builder agree; verifier/export use
  the same `item_sids.json`.
- D4: three zero-flow paths check full four-code equality.
- D5: host-asset test has `skipif`.
- Tests: candidate **97 passed**, identity **18 passed**; no training/SID/
  Stage3/Stage4.
