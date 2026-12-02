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

## Not changed

- `assets/` and their hashes.
- Stage2/Stage3 frozen budgets, batch, seed, beam and admission thresholds.
- The SID quality collision limit and the Stage4 verdict rules.
