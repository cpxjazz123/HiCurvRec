# Legacy Stage2 archive (2026-12-22)

Copies of old Stage2 mechanisms and old baselines, archived without modifying or deleting the source trees.

- `baseline/` — copied from `stage2_RQ-VAE/baseline/`:
  - `TIGER_2018_base_rq` (old TIGER baseline, historical read-only reference)
  - `TIGER_2018_beh_rq`
  - `TIGER_2018_graphcoord_rq`
  - `TIGER_2018_motifgraphsid_G_continuous_rq`
  - `TIGER_2018_motifgraphsid_v3_det_rq`
- `top_level/` — copied from `stage2_RQ-VAE/`:
  - all 25 `TIGER_2018_motifgraphsid_*` mechanism trees (E/F, G1–G13, G_*, v3_det).

Not copied (still active/current):
- `baseline/TIGER_2018_base_cbkrevive_rq` — current unified TIGER baseline
- `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq` — current hyperbolic iteration copy baseline
- `stage2_RQ-VAE/TIGER_2018_base_cbkrevive_rq` — current accepted candidate tree
- existing `_archive/` contents and `reproduce/`

Copy excludes `__pycache__`, `*.pyc`, `.pytest_cache`; source trees were left untouched.
