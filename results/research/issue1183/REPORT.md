# Issue #1183 - receipt cleanup, txt logs and git snapshot binding

## Fixed

1. **No phantom `.log` receipts:** issue1180/1181/1182 receipts and source
   hashes now contain only repository files. All test evidence is stored as
   `.txt`; the three issue directories have no `.log` entries in their manifests.
2. **One canonical test set:** full `97 passed in 52.10s`, targeted
   `22 passed in 16.99s`, receipt `4 passed in 0.20s`; the same `.txt` logs and
   counts are used by `STATUS.json`, `REPORT.md` and `RUN_LOG.md`.
3. **Git/source binding:** `run_workspace.freeze_run` records the bound git
   commit; the worker passes source digest, git SHA and run id to the child; the
   v63 trainer verifies the workspace source digest, snapshot file hashes and
   git commit, failing closed on any mismatch. The candidate test compares the
   five mechanism source files to `git show HEAD:<path>`.

## Verification

| check | result |
|---|---|
| full candidate suite | `97 passed in 52.10s` |
| targeted v63 tests | `22 passed in 16.99s` |
| completion receipt tests | `4 passed in 0.20s` |
| receipt path audit | no `.log`, no missing/untracked paths |
| `model/*.py` diff | none |

No training, Stage-2 launch, Stage3/4/R2, replay, rerank or postprocess.
