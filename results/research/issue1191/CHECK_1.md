# Issue #1191 checks

| gate | evidence |
|---|---|
| tracked paths + hashes + no `.log` | `verify_receipts.py`; #1187–#1190 PASS |
| canonical pytest log | `pytest_full.txt`: 80/62.55 |
| CI clean-runner gate | `.github/workflows/research-gates.yml` |
| export bypass/zero-L4/curvature contract | `tools/stage2_identity/export_contract.py` + tests |
| clean SHA lock | `tools/mcp_shared/sha_lock.py` + tests |
| Stage2/Stage3 expected SHA | service start signatures and worker checks |
| full v64 suite | 80 passed in 62.55s |
| training/eval forbidden | not run |
