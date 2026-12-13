# Issue #1178 check

| defect | repair | evidence |
|---|---|---|
| trainer not wired to frozen prefix / wrong L3 feature | `VW.forward_v63`, `VW.l3_features(out)`, `v63_wiring` loaders | `train_rqvae.py`, `test_v63_freeze.py` |
| export missing manifest/G1/real rejection | `VX.build_item_sids`, `run_g1_check`, `write_manifest`, plain RQVAE rejection test | `v63_export.py`, `test_v63_export.py` |
| target `.npz` untracked; absolute path; phantom SHA; timing conflict | committed target, relative path, recomputed receipts, `85 passed in 112.81s` | `target/`, `MODULE_CHECKS.json`, `pytest_full.txt` |
| host asset skipif | `pytestmark` skipif in operator tests | `test_v63_operator.py` |
| training/rerun | none | scope boundary |

Full candidate suite: `85 passed in 112.81s`, exit 0.
