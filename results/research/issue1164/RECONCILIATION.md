# Issue #1164 source and record reconciliation

## Source SHA

The run started from `a41d93291b`, but the actual Stage2 source snapshot
included two non-mechanism hotfixes that landed before the run:

- `53abacb83f`: `v61_export.py` runs `g1_check.py` with `cwd=REPO_ROOT`
  (`171d... -> 1b158...`);
- `0307bf5d16`: `train_rqvae.py` removes unused graph imports so the behavior
  graph contract is `NOT_APPLICABLE` (`3a4f... -> 9de43...`).

The actual source hashes are recorded in
`STAGE2_MANIFEST.json` / `STAGE2.json` under the run result. Neither change
touches the mechanism formula, `model/*.py` 4/4, or Stage 3.

## Formula

The audited mechanism uses signed monotonic weights
`w_e = exp(-eta*kappa_e)`, not `exp(-eta*|kappa_e|)`. The latter had a
Spearman degree confound of `-0.322760`; the signed form measures Pearson
`0.051968` / Spearman `0.051259`, both below `0.3`.

## Missing non-gate records

- `KMeans random_state=42`: contract value; v61 skips codebook re-initialization
  (Phase-1 codebooks are loaded frozen), so the current run record is
  `NOT_AVAILABLE` with this explanation, not silently omitted.
- `last_collapse_ratio`: the v61 trainer does not run the v60 shape collapse
  gate; recorded as `NOT_AVAILABLE`.
- `compile` status: the launcher status field reports its default `true`, while
  the actual trainer input config and `test_final.json` record `compile=false`.
  The trainer config is authoritative; no compiled training path was used.
