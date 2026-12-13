# Issue #1142 report - v51b–v59 retrospective and methodological correction

**Documentation-only; no training, no new training directory, no tuning.**

## Deliverables

| item | file |
|---|---|
| variant table + empirical slope | `VARIANT_TABLE.md` / `.json` |
| three-layer identifiability | `IDENTIFIABILITY.md` |
| M1/M2/m1 corrections | `METHODOLOGY_CORRECTIONS.md` |
| exclusions + reopening gates | `EXCLUSIONS_AND_REOPEN.md` |
| machine consistency audit | `consistency_check.py` / `CONSISTENCY.json` |
| frozen source manifest | `SOURCE_MANIFEST.json` |

## Variant summary

Every executed variant is below Phase 1 (`full=2,136`, `L1=11,604`):

| variant | full | L1 | fullΔ | L1Δ | fullΔ/L1Δ |
|---|---:|---:|---:|---:|---:|
| v51b | 1,776 | 9,716 | -360 | -1,888 | 0.1907 |
| v52 | 1,957 | 10,024 | -179 | -1,580 | 0.1133 |
| v53 | 1,725 | 8,589 | -411 | -3,015 | 0.1363 |
| v54 | 2,013 | 10,605 | -123 | -999 | 0.1231 |
| v56 | 1,879 | 10,143 | -257 | -1,461 | 0.1759 |
| v58 | 1,708 | 9,074 | -428 | -2,530 | 0.1692 |

Six-variant `fullΔ/L1Δ`: mean `0.1514`, range `0.1133–0.1907`. The
`full ≈ 0.15×L1` relation is a rough empirical regularity, not a law. v55 is
recorded as a supplementary row (`1,769 / 10,342`, slope `0.2908`) and is not
used in the six-variant mean.

## Three-layer identifiability

- **Edge (v57):** `|rho(Fhat, d_i+d_j)| = 0.966963`; no Stage2.
- **Component (v58):** `rho(beta_C, mean degree) = 0.681123`; `218/235`
  components have `beta=0`; `orth_triangle_pearson=0.155759`.
- **L1 partition (v59):** `reassigned=0.515107`; curvature cut `0.558508`;
  controls `0.532488 / 0.489140`; advantage `0.026020`; degree-matched moved-set
  Jaccard `0.859279`; `UNSTABLE`, no training.

## Methodological corrections

- **M1:** the v59 protocol specified paired swaps / one pass; the implementation
  ran ICM up to 20 sweeps (observed 4) with capacity 172. The `51.51%`
  reassignment is not a clean test of the preregistered swap mechanism.
- **M2:** the v59 diagnostic built centroids from the Phase 1 L1 buckets
  themselves. That circular proxy can hide a real curvature signal.
- **m1:** `active_fhat_q75=0.0`; 59.70% of active nodes have incident-mean
  `Fhat=0`, so `69.63%` is a nonnegative-half share, not a top-quartile share.

Consequence: v59 supports `UNSTABLE` for the code that ran, not a definitive
"curvature has no L1 information" claim.

## Decision

The target-side curvature prefix path (v51b–v58) and the uncalibrated proxy L1
repartition (v59) are frozen. Any reopening must first remove M1/M2 and show a
degree-matched-null advantage under the pre-registered gates; otherwise the
work moves outside the RQ-VAE prefix path with a new contract and authorization.

## Verification

`consistency_check.py` reproduces the table against the frozen artifacts:
**87 checks, 0 failed**. No Stage2/SID/Stage3/Stage4/R2/replay/training was run.
