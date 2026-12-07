# Issue #820 report — K_geo v18 on directed graphffl (5/5, Part 1)

Mechanism implementation and target construction only; no Stage2/3/4.

## Result

The zero-hand-tuned v18 formula is bound to the frozen directed FFL calibration
(`issue600`, sha `ca2eca4b…`, gain `0.1980303855`). All FFL curvatures are positive, so
`rho = 0`, `alpha = 0`, `gate = 0` and the kernel is the v13 balanced branch
`exp(g·f_bal(z−q50))`, `cap = 2.0456`.

| quantity | value |
|---|---:|
| target sha256 | `218fe7c174a8ebb25594153c1e18b17837a1b8e3b9970bba93b51bc9bf267677` |
| content digest | `a5aab89c2c2b1c6a011ecc5667d562318ee9650327c69352e0a02e53c2ffde12` |
| valid nodes | 6,883 |
| directed FFL edges | 71,310 |
| reweighted asymmetric entries | 135,128 |
| kernel min / q25 / q50 / q75 / max | 0.687285 / 0.891799 / 1.000000 / 1.088668 / 1.178928 |
| mean / std | 0.986989 / 0.112093 |
| enhanced / damped | 50.00% / 50.00% |
| v9 reference stats drift | 0.0 |
| Pearson / Spearman vs v9 | 0.964952 / 0.997316 |
| Procrustes vs v9 | 0.0583360253 |
| Procrustes vs Euclidean #498 | 0.9974607185 |

## Five-motif consistency

| motif | regime | alpha | gate | branch |
|---|---|---:|---:|---|
| graphwedge v11 #786 | mixed rho=1 | 1.0 | 0 | asymmetric envelope |
| graphm4 v11 #788 | all positive | 0 | 0 | v13 balanced |
| graphm3 v13 #797 | all positive | 0 | 0 | v13 balanced |
| graphrecip v18 #818 | mixed rho=5.2478 | 7.65e-8 | 1.0 | v9 tanh |
| **graphffl v18 #820** | **all positive** | **0** | **0** | **v13 balanced** |

One function, five regimes, identical constants.

## Artifacts

- candidate `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq/` (14 sourced files,
  `graphcoord.py` + `train_rqvae.py` modified, `curvdiff_ffl.py` + `geokernel_v18_ffl.py`
  + tests added; `model/*.py` 4/4 byte-identical);
- `61 passed` (`PYTEST.log`); 4-rank gloo smoke loss `30.431882567997853` (`DDP_SMOKE.log`);
  red proof against #773 (`RED_PROOF.log`);
- evidence `results/research/issue820/` (`DIAGNOSIS.md/json`, `PROVENANCE.json`,
  `TARGET_COMPARE.json`, `MODULE_CHECKS.json`, `VERDICT.md`).

Part 1 acceptance is complete. Training is not authorized by this issue.
