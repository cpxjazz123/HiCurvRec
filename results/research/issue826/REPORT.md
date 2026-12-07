# Issue #826 report — K_geo v20 score transition (graphffl, Part 1)

The score-composition hypothesis is confirmed for ffl and refuted as a five-motif
conjunction. No training.

## Result

At the sharp frontier gate (`w = clip((a-0.265)/0.02, 0, 1)`, `a = std(|c|)/mean(|c|)`):

| motif | v20 Procrustes vs reference | threshold | verdict |
|---|---:|---:|---|
| graphwedge vs v11 | 0.0435 | <0.05 | PASS |
| graphm3 vs v13 | 0.0081 | <0.05 | PASS |
| **graphm4 vs v11** | **0.1831** | <0.05 | **FAIL** |
| graphrecip vs v18 | 0.0000 | <0.05 | PASS |
| **graphffl vs v9** | **0.0000** | <0.03 | **PASS** |
| **graphffl K_min** | **0.820345** | >0.78 | **PASS** |

The v20 ffl target is **bitwise identical to the #774 v9 target**
(sha `e2db5b28…`, digest `6ce3fe…`, valid 6,883, 71,310 directed edges, 135,118
asymmetric). At `w=1` the mechanism is exactly the v9 score composition and `tanh`.

## Gate sweep

| gate | wedge | m3 | m4 | ffl vs v9 / K_min |
|---|---:|---:|---:|---|
| v18 | 0.0435 | 0.0081 | 0.0425 | 0.0583 / 0.6873 |
| lin `(a-0.16)/0.13` | 0.7857 | 0.0081 | 0.1831 | 0.0000 / 0.8203 |
| mid `(a-0.25)/0.05` | 0.1428 | 0.0081 | 0.1831 | 0.0145 / 0.7950 |
| **sharp `(a-0.265)/0.02`** | **0.0435** | **0.0081** | **0.1831** | **0.0000 / 0.8203** |

## Impossibility record

`a(m4)=0.789 > a(ffl)=0.291`; any monotone gate with `w_ffl ≥ 0.82` has `w_m4 ≥ 0.82`,
and m4 at `w=1` measures `0.1831`. Keeping wedge in-band needs `w_wedge ≤ ~0.005`, while
wedge `a=0.251` lies between m3 and ffl, so the gate must jump inside `(0.251, 0.291)`.
Satisfying all five requires a non-monotone window around `a≈0.291` — a fitted motif
selector, forbidden by the no-branch/no-fitted-transition constraint. The v20 sharp gate
is the best monotone frontier: 4/5 fidelity plus the exact ffl repair.

## Artifacts

- candidate `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v20_rq/` (14 sourced files,
  `graphcoord.py` + `train_rqvae.py` modified, `curvdiff_ffl.py` + `geokernel_v20_ffl.py`
  + tests added; model 4/4 byte-identical);
- target sha `e2db5b28…` (= v9), `57 passed` (`PYTEST.log`), 4-rank gloo smoke loss
  `30.431882567997853` (`DDP_SMOKE.log`);
- `results/research/issue826/` (`DIAGNOSIS.md/json`, `PROBE.json`, `PROVENANCE.json`,
  `VERDICT.md`, `MODULE_CHECKS.json`).
