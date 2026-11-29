# Issue #295 — RUN_LOG

## Freeze (2026-11-29)

* issue: #295 `Stage2: curvature-guided L2 near-tie assignment within a fixed L1 prefix`
* body: `results/research/issue295/ISSUE_BODY.md`
* INFRA_MODE = `FROZEN`; training: **no** — the frozen `TIGER_2018_beh_rq` checkpoint is re-exported
  with the native L1 locked and only the near-tie L2 choices resolved by the curvature score.
* Instruments: the #277 evaluator, the 2018 population (24,772 rows), the native control SID
  `a4aae887…`; the #291 pair percentile table (`weights_2018.npz`).

## Acceptance (frozen)

* N1 code path/shapes/off-consistency/synthetic intervention/fallback; the off mechanism restores
  the native export bitwise.
* N2 candidate L1 codes and L1 P/N identical to the native item by item.
* N3 the full SID collision C point estimate does not rise.
* N4 primary: among the positive relations sharing the native L1, the L2 prefix sharing rate;
  the candidate must beat **each** control (co-occurrence, within-cell shuffled curvature) with a
  paired anchor bootstrap 95 % CI lower bound > 0; the L2 negative sharing rate (standard level-2
  negative mass) point estimate must not rise.
* N5 report the full P/N/C, the L2 positive/negative retention, coverage, quantisation error and
  code usage.
* N6 evidence in `results/research/issue295/`; close on a comparable evaluation.
