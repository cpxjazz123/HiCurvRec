# Issue #1121 diagnosis - why v49 failed and what v50 changes

## Observed failure (#1120)

v49 built `L=I-S`, took the top-64 heat components by magnitude, and got an
unusable target:

- 2,052 valid nodes form **235 weak components**.
- `L` has at least 235 zero eigenvalues; the top-64 eigenvalues were
  `[-2.79e-15, -6.49e-16]`.
- Heat weights were all `1.0`; `t=exp(-kappa_mean)` changed the target by
  `8.88e-16`, so curvature could not affect the selected subspace.

## Competing explanations

| id | explanation | status | evidence |
|---|---|---|---|
| H1 | v49 selected zero modes, so `t` has no effect | `SUPPORTED` | `results/research/issue1120/DEGENERACY.json` |
| H2 | zero modes are genuinely needed as component means | `INCONCLUSIVE` | not tested as an active target; v50 keeps them in `H_t` |
| H3 | nonzero-mode filtering restores a curvature-dependent operator | `SUPPORTED` (operator level) | v50 nonzero weights range `0.2418..0.9927` |
| H4 | nonzero heat target improves Stage3 L1/full | `UNTESTED` | first-stage issue forbids training |

## v50 causal change

1. Explicitly split `|lambda| <= 1e-8` (235 zero modes) from nonzero modes.
2. Keep zero weights exactly 1 in `H_t`.
3. Select the top 64 **nonzero** heat modes (smallest nonzero eigenvalues) for
   the active target. This is the key difference from v49: zero modes cannot
   consume the active 64 columns.
4. The nonzero weights are strictly below 1 and vary with `t`, so curvature
   changes the operator.
5. Rank 32 standardization/seed is unchanged from Phase 1.

## Six pre-training questions (required before a later training issue)

1. **Problem to solve:** v49's active target was curvature-independent because
   its top-64 was entirely zero modes.
2. **Evidence:** 235 components, zero eigenvalue range, `max|weight-1|=2.0e-15`,
   `t`-effect `8.9e-16` (#1120).
3. **Why this mechanism acts on it:** v50 excludes zero modes from the active
   64 and filters only nonzero modes; measured nonzero weight range is
   `0.2418..0.9927`.
4. **Substantive difference from prior failures:** v49 selected zero modes;
   v50 selects nonzero modes, while retaining zero weights in `H_t`.
5. **Success metric for this first stage:** exact zero mode count 235,
   nonzero 1817, zero weight 1, nonzero weights positive/finite/varying with
   `t`, `H_t` PSD, target SHA/digest, 69 tests.
6. **If later Stage3 is negative:** record L1/L2/L3 and test whether zero-mode
   component means must be included in the active target; do not tune `t`.

## No-training boundary

Issue #1121 explicitly says first-stage only. No Stage2, SID, Stage3, Stage4,
R2, replay, or training was run.
