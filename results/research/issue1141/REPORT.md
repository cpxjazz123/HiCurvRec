# Issue #1141 report - curvature-weighted L1 prefix partition

## Result

**UNSTABLE**; implementation and offline screening only, no training.

| run | cut reduction | original-cut reduction | reassigned | fraction | Jaccard moved |
|---|---:|---:|---:|---:|---:|
| curvature | 0.558508 | 0.558508 | 1,057 | 0.515107 | 1.000000 |
| global shuffle | 0.532488 | 0.474762 | 1,045 | 0.509259 | 0.763423 |
| degree-matched | 0.489140 | 0.466489 | 1,057 | 0.515107 | 0.859279 |

- `eta=59.359652`; graph nodes 2,052; edges 3,578; base L1 unique 250.
- `rho(c, degree)=0.051238`; clip share `0.029067`.
- Curvature advantage over the best control `0.026020`.
- Moved items: mean incident `Fhat=-0.030727` (active `0.0`);
  `69.63%` in the top active quartile, `28.29%` in the bottom quartile.
- Reassignment `51.51%` > the pre-registered `10%` upper bound; moved sets
  overlap the controls (`Jaccard 0.86` with degree-matched).
- No Stage2/SID/Stage3/Stage4/R2; no training; no replay; no tuning.

## Implementation

- Tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v59_l1curv_rq`.
- Phase 1 target unchanged; only L1 prefix may change.
- `model/layers.py`, `model/model.py`, `model/__init__.py` byte-identical;
  `model/utils.py` gains only `random_state=42`.
- Unit tests: `72 passed` for the full tree; `8 passed` for the new module.
- Diagnostic wall: `6.68 s` warm (`28.40 s` first cold run).
- Host gates: exact small-graph curvature; `eta=0` and zero-curvature bitwise
  return; Phase 1 SID bitwise under both; missing host assets skip per #1139.

## Interpretation

The L1 curvature cut is not identifiable as a curvature effect: random and
degree-matched reweightings produce nearly the same cut reduction and nearly
the same moved items. The mechanism is therefore stopped before training.
