# Issue #1162 check log

| check | evidence | result |
|---|---|---|
| target identity consistency | `target_identity.json` / `FINAL_AUDIT.json` | T0/Tk/digest/eta/rho/t agree |
| tracked target SHA | `source_hashes.txt` | target SHA `7d10e4b7...` |
| v61 adapter discovery | `tools/stage2_identity/export_check.py` | found; missing adapter raises |
| plain fallback regression | `test_export_manifest_agreement.py` | pass |
| v61 tests | `tests/pytest_v61.log` | 77 passed |
| Stage2 identity tests | `pytest_stage2_identity.log` | 14 passed |
| full zero-flow SID | `test_zero_flow_full_sid_reproduces_phase1` | array_equal |
| host skip guards | `pytest_v61.log` | host tests skip cleanly |
| Pearson/Spearman gate | target identity | 0.05196849 / 0.05125920 |
| anti-idle metrics | target identity | rel 0.08148059, moved 0.15924209 |
| training | none | no Stage2/SID/Stage3/Stage4/R2 |
