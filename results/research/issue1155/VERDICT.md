# Issue #1155 verdict

**PASS (evidence alignment only; no training).**

| requirement | actual | evidence | verdict |
|---|---|---|---|
| rerun all tests and update log | **25 passed** (18 + 7) | `stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/tests/pytest_v60.log` | PASS |
| align `test_v60f.py` SHA | `2b23b021cbf951d679b0fb694612f89df1d3480adbb231117013994dc203e8ee` | `MODULE_CHECKS.json` | PASS |
| fill `STAGE2_MANIFEST.model_files` 4/4 | all four model hashes present | `export_probe/STAGE2_MANIFEST.json` | PASS |
| manifest digest | `.sha256` matches; `stage2_changed=0`; L1 mismatches 0 | `export_probe/STAGE2_MANIFEST.sha256` | PASS |
| all pinned hashes consistent | 18 files, `bad=[]` | `check_hashes.py` output | PASS |
| S_single protocol | prior single-card 1024x4, seed 42, 1000 ep + Stage3 150 ep; reference only | `results/research/issue1154/CONTRACT.md`, `REPORT.md` | PASS |
| no mechanism/model/training change | only evidence/test log and one extra test removal | `git diff` | PASS |
| no Stage2/SID/Stage3/Stage4/R2 | none run | `CHECK_1.md` | PASS |
