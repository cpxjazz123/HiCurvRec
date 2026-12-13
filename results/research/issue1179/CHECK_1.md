# Issue #1179 check

| defect | repair | evidence |
|---|---|---|
| `ExportRQVAE(model=plain)` bypass | constructor raises; `_raw()` has no fallback | `v63_export.py`, real RQVAE test |
| incomplete skipif | graph + Phase-1 target + Phase-1 SID checks | `test_v63_target.py`, `test_v63_export.py` |
| issue1177 phantom `.log` paths | removed; all receipt paths exist | `MODULE_CHECKS.json`, `source_hashes.txt` |
| full suite | `85 passed in 112.81s` | `pytest_full.txt` |
| training / eval | none | scope boundary |
