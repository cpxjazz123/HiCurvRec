# Issue #479 infrastructure record

Mode declared for this issue: **FROZEN** (the issue authorizes a candidate mechanism, not new
public infrastructure). Two existing path defects were required to complete the full chain and
are recorded here rather than silently changing admission semantics.

## 1. SID quality embeddings resolution

`tools/research/stage2/sid_quality.py::_embeddings_for_sid` searched immutable `_runs`
snapshots only. A top-level `results/stage2_RQ-VAE/<arm>/item_sids.json` therefore fell back
to the 2023 embeddings and refused the 2018 arm with `24587 embeddings cannot describe 9922
SID rows`.

Fix: also read `stage2_RQ-VAE/<arm>/train_rqvae.py` and use its declared `EMBEDDING_FILE`.
No threshold or measurement formula changed.

## 2. Stage4 top-level SID metrics path

`tools/stage4/audit.py::_check_sid_metrics` used `sid.parents[1].name`; for a top-level arm
that is `stage2_RQ-VAE`, producing `results/stage2_RQ-VAE/stage2_RQ-VAE/...`. It now falls
back to `sid.parent.name` when the parent is the result root. Immutable `_runs` paths are
unchanged.

## 3. Stage3 refuses a new unbound direct-launch SID

The direct `launcher.launch` path writes into `results/stage2_RQ-VAE/<arm>/` without an
`_runs/<run_id>/<arm>/result` workspace, so its checkpoint cannot carry executed-run
provenance and the R2 archiver must refuse it. `tool_stage3_start` now calls
`tools.stage2_runtime.run_workspace.require_formal_sid` after the SID quality gate: an
unarchived top-level SID is refused **before dispatch** with the exact rebind command.
SIDs already present in `results/research/issue139/r2_ledger.json` remain the historical
UNVERIFIED exception. A direct launch that ends without a bound checkpoint also writes
`PROVENANCE_MISSING.json` beside the result, so the gap is visible immediately.

Regression tests: `tools/research/stage2/tests/test_archive_generation_gate.py` and
`tools/genrec-mcp/tests/test_stage3_requires_immutable_generation.py`.

## Not changed

- `assets/` and their hashes.
- Stage2/Stage3 frozen budgets, batch, seed, beam and admission thresholds.
- The SID quality collision limit and the Stage4 verdict rules.
