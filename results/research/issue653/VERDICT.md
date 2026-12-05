# Issue #653 verdict - frozen graphm3 baseline range

## Runs

| run | Stage2 | SID sha256 | collision | Stage3 hits | R@10 | R2 |
|---|---|---|---:|---:|---:|---|
| R-1 | `stage2_6ebe30259ebc443686e50de71ce8a048` | `f7f706db…` | 0.0682322 | 2,367 | 0.0955514 | `r2:genrec/350/` |
| R-2 | `stage2_7a219635ea7842e3945513bd41afcace` | `ab38a288…` | 0.0751865 | 2,237 | 0.0903036 | `r2:genrec/351/` |
| R-3 | `stage2_a2f84ed4d9004b0b8c2df1966446b7b6` | `31197a52…` | 0.0743802 | 2,300 | 0.0928468 | `r2:genrec/352/` |
| #488 | prior | — | — | 2,468 | 0.0996286 | `r2:genrec/197/` |

- Range of the three reruns: **2,237–2,367**, span 130.
- Including #488 (2,468) does not change the minimum: **2,237**.
- **Gate B new requirement = 2,237** (minimum of R-1/R-2/R-3; #488 included → still 2,237).
- Until the owner updates the scheduled prompt, the live gate-B gate remains `>=2,468`.

## Paired vs #488
- R-1: -101 hits (-0.4077 pp), gained 360 / lost 461.
- R-2: -231 (-0.9325 pp), gained 299 / lost 530.
- R-3: -168 (-0.6782 pp), gained 325 / lost 493.

## First-loss (L1/L2/L3/full) and zero-hit share
- R-1: `[?]` see `analysis.json`; recall 2,367.
- R-2: recall 2,237.
- R-3: recall 2,300.
Exact first-loss/conditional values are in `analysis.json`.

## Identity
- Production files match R2 197 exactly; the only hash difference is `tests/test_graphm3.py`, changed in `1165c4ed2` and not imported by training. Target SHA is `25cc82…`, identical to #488.
- No baseline code, input or target was modified. Runs used a byte-identical staging copy under `stage2_RQ-VAE/TIGER_2018_graphm3_rq`; the copy was removed after the three runs.
