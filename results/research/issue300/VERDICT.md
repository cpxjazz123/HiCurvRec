# Issue #300 — VERDICT

## Mechanism

The native positives/negatives, the sampling order, the native loss and the gradient paths unchanged;
one additional independent contrastive branch (its own sampler stream and softmax denominator) over
the same anchors: K = 4 extra positives and K = 4 shared negatives (identical item by item across the
two arms); the arms differ only in the extra-positive rule inside the matched co-occurrence stratum
(co-occurrence order vs triangle-first). The coefficient lambda = 0.0011375 from the gradient budget
(the branch's encoder gradient = 2 % of the reconstruction + native behaviour gradient). The
selection tables come from the training graph only; 3,543 of 9,885 anchors covered.

## Evidence

* the branch table integrity (3,543 covered anchors, K = 4/4) and the off switch (lambda 0 -> zero
  contribution) PASS; the branch reaches the encoder (real-path gradient test PASS).
* three 1000-epoch arms; SIDs: native `a4aae887…`, cooc branch `5d232671…`, triangle branch
  `d08592d5…` (full-file sha256 in `EVAL_300.json`).

## Evaluation (2018 population, 24,772 rows; paired bootstrap 2,000)

| arm | P | N | C | distinct L2 |
|---|---|---|---|---|
| native | 0.153439 | 0.007450 | 0.046362 | 6,658 |
| co-occurrence branch | 0.155781 | 0.007080 | 0.043540 | 6,826 |
| triangle branch | 0.156184 | 0.007436 | 0.049184 | 6,652 |

| comparison | ΔP | 95 % CI | ΔN | ΔC |
|---|---|---|---|---|
| **triangle vs cooc (primary)** | **+0.000404** | [−0.002341, +0.003029] | +0.000356 | **+0.005644** |
| cooc vs native | +0.002341 | [−0.000607, +0.005370] | −0.000370 | −0.002822 |
| triangle vs native | +0.002745 | [−0.000323, +0.005572] | −0.000014 | +0.002822 |

## Verdict

* **Q1 implementation**: PASS (off switch; branch table; encoder-only gradient).
* **Q2 activation**: PASS (the branch runs on the pair stream from epoch 500; 3,543 covered anchors;
  the coefficient is non-zero and the gradient is measured).
* **Q3 primary (triangle vs cooc)**: **FAIL** — ΔP = +0.000404 with the CI containing zero, and both
  N and C rise (C +0.005644). The triangle preference adds no reliable gain over the same branch with
  the co-occurrence rule, and it worsens the collision rate.
* **Whole-branch vs native (secondary)**: neither arm reaches significance (cooc ΔP +0.002341,
  CI [−0.000607, +0.005370]; triangle +0.002745, CI [−0.000323, +0.005572]); the cooc arm is the
  only one that also lowers N and C (−0.00037 / −0.00282).

## Knowledge increment

The additional branch produces a small **positive but insignificant** P trend (+0.0023 to +0.0027 vs
the native), and the triangle-closure preference — the only variable the issue isolates — is
indistinguishable from zero and costs C (+0.0056). Combined with #299 (the matched-stratum precision
shows no triangle gain), the triangle-closure selection carries no reliable value for the
behaviour-preservation objective. The co-occurrence branch arm is the only configuration in this
series that moves P, N and C all in the favourable direction (though not significantly); it is
recorded as a lead for a properly powered (single-run) follow-up.

## Status

Q1–Q2 PASS, Q3 FAIL. Closed as a **negative scientific result** per the issue's closing rule.
