# Issue #1192 design: local-only anti-rework loop

## Hook closure

`local_gates.require_hooks_path` checks `core.hooksPath == .githooks` before any
work and prints the exact repair command on failure. `pre-commit` uses staged
paths; `pre-push` uses `origin/main...HEAD` with a local fallback.

## Receipt closure

`tools/research/generate_receipt.py` is the only numeric receipt writer. It runs
one canonical pytest, keeps `pytest_full.txt`, parses passed/failed/duration,
writes STATUS/REPORT/RUN_LOG, hashes every receipt file and explicitly named
source file, stages the result and calls the verifier. Any failure is returned
non-zero.

## No-host and startup closure

`local_gates.run_no_host_assets` copies changed candidate trees under
`results/research/` without a sibling `assets/` directory; candidate tests must
carry `skipif` or they fail the hook. Stage2 workers additionally call
`export_contract.check_tree(tree)` before `freeze_run` and training.

## Historical snapshots

`verify_receipts.py --historical` verifies `MODULE_CHECKS.json.historical.files`
with `git show <commit>:<path>`. Normal current-HEAD verification ignores only
declared historical paths that no longer exist.
