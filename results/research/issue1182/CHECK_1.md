# Issue #1182 checks

| requirement | evidence |
|---|---|
| no zero-L4 export fallback | `v63_export.ExportRQVAE.export_sid` |
| collision extension shared in export module | `v63_export.extend_collisions` |
| L1/L2, G1=0, four-code uniqueness | `build_item_sids`, 5,191/9,922 test |
| `export_sid()` entry covered | `test_export_sid_three_column_entry_extends_and_is_unique` |
| host skipif complete | `test_v63_collision.py` pytestmark |
| source/git identity fail-closed | `_require_source_identity`, `_require_git_head`, env propagation |
| receipt/log counts aligned | issue1180/issue1181/issue1182 hashes |
| full suite | `97 passed in 18.34s` |
| training/eval forbidden | not run |
