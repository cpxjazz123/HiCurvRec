# Issue #1159 audit - #1158 closure artifacts and v61 hypothesis

## Audit target

- `HEAD` checked: `3a274a4cf61861380668f446b1c724c3986b7eec` (then updated by this commit).
- Earlier #1159 finding was based on `9f3885cb80`; at that revision the two
  hypothesis files were indeed absent. They are now present in `main`.

## Present and hash-checked

| file | sha256 |
|---|---|
| `results/research/issue1158/V61_HYPOTHESIS.md` | `f6b1b7787b30a9f01d51e4112f5653409fbd345789fe2fa57304db507947a7ba` |
| `results/research/issue1158/V61_HYPOTHESIS.json` | `c4dc8b926e7da3bf42e8868e9124014f54ee050fe37b4bb8d7a7df5327c7e242` |
| `results/research/issue1158/STATUS.json` | `2e6aa03ca5514bb2f72ceb7f37b41df08ed5d0fd3b7fc36cf26b541b9c84886b` |
| `results/research/issue1158/VERDICT.md` | `63c41585627725650c288c3b7f3232e8ef617713f0a5e4891672d86a9007ebe0` |

The hypothesis JSON contains the explicit residual/curvature/cost formulas,
fixed `lambda`, baseline Sinkhorn constants, model boundary, zero-flow identity,
and G1-G4 fields. The markdown contains the same formulas plus the execution
boundary.

## Gate evidence

### G1

`V61_HYPOTHESIS.json` requires `col1=0/9,922` and `col2=0/9,922`, changing only
column 3. `V61_G1_FIXTURE.json` is a **design fixture only** (Phase-1 col1/col2
copy, 50 column-3 values changed) used to exercise the checker; it is not a
trained v61 target. `g1_check.py` result: `col1_mismatches=0`,
`col2_mismatches=0`, `pass=true` (see `G1_V61_DESIGN_CHECK.json`).

The v60g negative control remains `col1=0`, `col2=7,127`, `pass=false`.

### G2

Design: L1 Jaccard `1.0`, L2 Jaccard `1.0`; L3 Jaccard is measured and must be
`<1.0` only when the mechanism is active, and `1.0` at `lambda=0`. No value is
claimed before a v61 run.

### G3

The hypothesis pre-authorizes a per-query dump before Stage3 and labels
`GENREC_COUNT_ONLY=1` as `ATTRIBUTION_UNDERPOWERED` for pure-query attribution.

### G4

The hypothesis states the observed `L3|L2` gain (`+0.0405..+0.1094`) and 8/8
L1-loss trade-off, explains it through changed token targets/beam scores, and
pre-registers the falsifier `L1 hits < 11,604` or any L1/L2 token movement.

## Boundaries

No Stage2/SID/Stage3/Stage4/R2, no training, rerun, rerank, tuning, or
`model/*.py` change. This issue is documentation/evidence only.
