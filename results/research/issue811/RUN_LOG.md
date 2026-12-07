# Issue #811 Run Log

- 2026-12-07: read `reprodce_data/SOURCES.md` + `md/20_HiD-VAE.md`; confirmed no usable official repository (HTTP 410), so the reference path is `paper`.
- 2026-12-07: copied the frozen baseline into `stage2_RQ-VAE/reproduce/TIGER_2018_hidvae_rq`, removed the baseline behaviour-contrastive files, and set `ARM_NAME=TIGER_2018_hidvae_rq`.
- 2026-12-07: wrote the red tests first (`tests/test_hidvae.py`), then implemented `hidvae.py` (recon / codebook / commitment / tag alignment / focal prediction / uniqueness / total), `hierarchical_tags.py` (nested K-Means 32/128/512, seed 42), and the trainer wiring.
- 2026-12-07: `pytest tests -q` -> **14 passed** (`results/research/issue811/PYTEST.txt`).
- 2026-12-07: 1-epoch real-entry smoke `scripts/smoke_1epoch.py`: loss 40.0213, recon 0.38813, align 24.8431, pred 14.6016, unique 0.09324; SID exported for 9,922 items.
- 2026-12-07: `scripts/verify_reload.py`: `differing_items=0`, 1-epoch raw collision 0.64876 (smoke only; not a formal 1000-epoch SID).
- 2026-12-07: evidence and audit pending.
- 2026-12-07: independent reference checks written to `results/research/issue811/alignment_metrics.json` (`behavior_check.py`); all nine behaviors pass, cumulative-vs-manual max error 1.19e-07, reload 0.
- 2026-12-07: ALIGNED evidence written to `results/research/issue354/mechanism_evidence/TIGER_2018_hidvae_rq/alignment/f9036ad40de34ec8e2c4d3b6f679373a6d96d0cb__noconfig__issue811.json` (paper path, reprodce_data artifacts hashed).
- 2026-12-07: HiD-VAE registered in `results/research/issue354/ACCEPTANCE.json`; `audit_ten.py` -> `ALIGNED (20/20)`.
- 2026-12-07: commits `356d0074ad` (implementation) and `535ddd8f9c` (evidence) pushed to `main`; remote confirmed at `535ddd8f9c`.
- 2026-12-07: committed the imported `model/` package (`f9036ad40d`) and re-registered the evidence under that commit/digest (`bbe8e7a6…`); the pre-docstring evidence `356d0074ad…` remains as history.
