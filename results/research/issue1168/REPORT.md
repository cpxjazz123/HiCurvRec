# Issue #1168 report - v62 export adapter and receipt repairs

## D1 - shared export adapter

`tools/stage2_identity/export_check.py` now discovers `v62_export.py` after
`v60`/`v61`. A tree whose trainer imports `v62_wiring`/`v62_export` but has no
adapter raises instead of silently falling back to plain `RQVAE.get_indices`.

`v62_export.py` now provides `ExportRQVAE`, `validate_manifest`, and a
`write_manifest` signature with optional `anchor_mask` (defaults to the frozen
target anchor). The repository export-adapter tests pass (`18 passed`), including
a regression that a plain three-column `get_indices` table is rejected by the
anchor gate.

## D2 - zero phantom SHA

`results/research/issue1167/{MODULE_CHECKS.json,source_hashes.txt}` now list
**38 real files**, including the target `.npz` and all run logs. Every listed
path exists and `sha256sum -c` passes. The previously missing target and logs
are committed with explicit `.gitignore` exceptions.

## D3 - moved-fraction and offline filename口径

The target identity now records:

- full table: `moved_fraction = 155/9922 = 0.0156218504`;
- tail: `tail_moved_fraction = 155/5641 = 0.0274773976`;
- content digest is built from the full-table value.

`verify_v62_offline.py` and `export_check.py` both use
`results/research/issue1167/export_check/item_sids.json`; no
`real_tail_sids.json` remains.

## D4 - complete zero-flow SID

Added a three-case zero-flow test (`eta=0`, all `kappa=0`, all `kappa=c`) that
asserts the complete four-column SID (including L4) equals Phase 1 bitwise.

## D5 - clean-checkout guard

The reciprocal target test in `tests/test_graphrecip.py` now has a
`pytest.mark.skipif` for absent host assets.

## Verification

- Candidate tests: **97 passed**.
- Stage2 identity tests: **18 passed**.
- `sha256sum -c`: **38/38 OK**, zero phantom paths.
- `model/*.py`: 4/4 byte-identical to the baseline.
- No Stage2, SID export, Stage3, Stage4, R2, rerank, or postprocess was run.
