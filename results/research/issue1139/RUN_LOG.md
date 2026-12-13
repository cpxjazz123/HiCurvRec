# Issue #1139 run log

| step | command | result |
|---|---|---|
| host target tests | `python3 -m pytest .../tests/test_formanorth.py -q` | 12 passed |
| host full tree | `python3 -m pytest .../tests -q` | 76 passed |
| clean worktree | checkout tracked HEAD, copy current v58 tree/identity | assets absent |
| clean worktree test | `python3 -m pytest .../tests/test_formanorth.py -q -rs` | 12 skipped, missing both assets |
| target SHA | `sha256sum` | `e49da2f50b9d...` unchanged |
| model parity | `cmp` 4 files | 4/4 |
| training | none | not run |

The clean worktree was removed after the run.
