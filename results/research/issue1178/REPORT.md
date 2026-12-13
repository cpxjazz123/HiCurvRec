# Issue #1178 - v63 trainer wiring, export gates and target artifact

## Fixed

- **D1 trainer wiring:** `train_rqvae.py` now loads the frozen Phase-1 model via
  `v63_wiring`, trains through `VW.forward_v63`, feeds only
  `VW.l3_features(out)` (`q3`) to the L3 target head, and exports through the
  v63 cell-lock path. The new freeze test checks that L1/L2 parameters do not
  change across a step.
- **D2 export completion:** trainer export calls `VX.assert_frozen_l12`,
  `VX.build_item_sids`, `VX.run_g1_check` and `VX.write_manifest`; the real
  plain-`RQVAE.get_indices` rejection test passes.
- **D3 target artifact:** the 7.6 MB target `.npz` is committed under
  `results/research/issue1177/target/v63_t63_coords.npz` via the explicit
  `.gitignore` exception; `target_identity.json` uses a repository-relative
  `target_path`. Phantom `MODULE_CHECKS` paths and the 13.44 s/12.91 s
  conflict are removed; final full log is `85 passed in 15.01s`.
- **D4 host skipif:** `test_v63_operator.py` now skips without host graph or
  Phase-1 assets.

## Evidence

- `results/research/issue1177/TARGET_PREFLIGHT.json`
- `results/research/issue1177/target/target_identity.json`
- `results/research/issue1177/target/v63_t63_coords.npz`
- `results/research/issue1178/pytest_full.txt` (`85 passed in 15.01s`)
- `results/research/issue1177/MODULE_CHECKS.json` and `source_hashes.txt`
- `stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq/v63_export.py`
- `stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq/train_rqvae.py`

## Boundary

No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank or postprocess.
v62 remains frozen; no run is authorized.
