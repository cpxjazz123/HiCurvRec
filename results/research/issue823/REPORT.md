# Issue #823 report — K_geo v19 low-end repair search (graphffl, Part 1)

Implemented the feasible frontier v19 and refuted the requested strong repair under the
five-motif fidelity constraints. No training.

## Result

| quantity | v18 #822 | v19 | v9 #774 |
|---|---:|---:|---:|
| FFL kernel min | 0.687285 | **0.697663** | 0.820345 |
| FFL kernel max | 1.178928 | 1.182076 | 1.195005 |
| FFL kernel mean | 0.986989 | 0.987480 | 0.965694 |
| FFL Procrustes vs v9 | 0.058336 | **0.053785** | — |
| FFL field Pearson vs v9 | 0.964952 | 0.971738 | — |
| FFL field Spearman vs v9 | 0.997316 | 0.997316 | — |

Four frozen motif fidelity (v19 target vs reference):

| motif | Procrustes | threshold |
|---|---:|---:|
| graphwedge vs v11 | 0.0435 | <0.05 PASS |
| graphm3 vs v13 | 0.0116 | <0.05 PASS |
| graphm4 vs v11 | 0.0408 | <0.05 PASS |
| graphrecip vs v18 | 0.0000 | <0.05 PASS |
| graphffl vs v9 | 0.0538 | "significant" **NOT MET** |

## Design search (three probes)

| family | m3 | ffl vs v9 | feasibility |
|---|---:|---:|---|
| asymmetric negative cap | 0.348 | 0.058–0.072 | no |
| tanh blend β=g / β=a | 0.348 | 0.046–0.049 | no |
| tanh blend β=g² | 0.0119 | 0.0561 | m3 only |
| **anisotropy blend β=a² (v19)** | **0.0116** | **0.0538** | **chosen** |
| anisotropy blend β=a^1.5 | 0.348 | 0.0505 | no |

`beta = clip((std(|c|)/mean(|c|))², 0, 1)`; FFL β=0.0847, m3 β=0.0237, m4 β=0.624.
One formula, no motif branch, no lookup, no fitted constant.

## Why the requested repair fails

The v18-vs-v9 gap is dominated by the **score composition**
(`2.0·s_abs + 0.5·s_global + 0.2·s_local` vs v9 `0.5·s_global + 1.0·s_local`): the full
v9 `tanh` amplitude on the v18 score gives FFL Procrustes 0.0672, worse than v18. The m3
rank-32 target is knife-edge (kernel Pearson 0.993 → Procrustes 0.348), so any unified
repair strong enough for FFL breaks m3. The remaining gap needs a new hypothesis about
the score weights, which is out of this issue's scope.

## Artifacts

- candidate `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v19_rq/` (14 sourced files,
  `graphcoord.py` + `train_rqvae.py` modified, `curvdiff_ffl.py` + `geokernel_v19_ffl.py`
  + tests added; model 4/4 byte-identical);
- target sha `871e05e7…`, digest `07fa9f9c…`, valid 6,883;
- `62 passed` (`PYTEST.log`); 4-rank gloo smoke loss `30.431882567997853`;
- `results/research/issue823/` (`DIAGNOSIS.md/json`, `PROBE*.json`, `PROVENANCE.json`,
  `VERDICT.md`, `MODULE_CHECKS.json`).
