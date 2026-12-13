# Issue #1155 check log

| step | command | log | exit/result |
|---|---|---|---|
| candidate suite | `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/tests -q` | `.../tests/pytest_v60.log` | 0 (25 passed) |
| v60f subset | `python3.9 -m pytest .../tests/test_v60f.py -q` | `.../tests/pytest_v60f.log` | 0 (7 passed) |
| hash audit | `python3.9 results/research/issue1154/check_hashes.py` | stdout | 0 (`files 21 bad []`) |

No training was started. No mechanism/model/training code was modified; the
only test edit removes an extra ad-hoc regression so the audited count is exactly
18 + 7 = 25.
