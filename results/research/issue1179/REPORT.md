# Issue #1179 - v63 export bypass, skipif and phantom-receipt repair

## Fixed

1. **Export bypass:** `ExportRQVAE(model=...)` now raises immediately; `_raw()`
   has no plain-model fallback. A real `RQVAE` is rejected both directly and as
   a wrapped constructor argument.
2. **Host skipif:** `test_v63_target.py` and `test_v63_export.py` now require
   the forward graph, Phase-1 target and Phase-1 SID before running.
3. **Phantom receipts:** the six nonexistent `.log` paths were removed from
   `results/research/issue1177/{MODULE_CHECKS.json,source_hashes.txt}`; all
   remaining paths are repository files with matching SHA-256.

## Evidence

- `results/research/issue1179/pytest_full.txt`: `85 passed in 112.81s`, exit 0
- `results/research/issue1177/MODULE_CHECKS.json`
- `results/research/issue1178/MODULE_CHECKS.json`
- `stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq/v63_export.py`
- `stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq/tests/test_v63_export.py`
- `stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq/tests/test_v63_target.py`

## Boundary

No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank or postprocess.
v62 remains frozen; no run is authorized.
