# Issue #294 — VERDICT

## Mechanism

The auxiliary term: the one-sided penalty `mean relu(JS(s_source || s_target) − bound)` over the
native positive pair batch, where the soft assignments are `softmax(−d_L1²/T)` at the frozen
temperature `T = 0.004693973809480667`, the bound `b = b_hi − (b_hi − b_lo)·p` uses the per-pair
percentile of the configured signal (`bound_lo = 0.3011900782585144`,
`bound_hi = 0.6784560084342957`), the coefficient is `lambda = 0.002151645952835679` (the aux
encoder gradient = 2 % of the reconstruction + behaviour gradient), and pairs without a defined
percentile are excluded. The L1 codebook is detached in the aux branch (frozen); only the encoder
is updated. Three arms differ only by the percentile signal: **curvature** (the #291 conditional
BFS percentile), **cooc** (the within-cell percentile of the pair's co-occurrence multiplicity),
**shuffled** (the within-cell permutation of the curvature percentiles, seed 42).

## Calibration (training distribution only, frozen before the runs)

`CALIBRATION_294.json`: T, the bound range (the JS P25/P75 at T), lambda from the gradient budget,
coverage 68.26 %. No validation data touched.

## Pre-training evidence

* the reference test: the aux penalty equals the hand-computed JS/bound formula (≤ 1e-6);
* the L1 codebook gradient is None through the aux branch; the encoder receives finite gradients;
* the higher percentile tightens the bound and increases the penalty;
* pairs without a percentile are excluded; the coefficient 0 zeroes the contribution.
All five tests PASS (`tests/test_aux_consistency.py`).

## Evaluation (2018 population, 24,772 rows; paired bootstrap 2,000)

| arm | P | N | C | distinct L2 |
|---|---|---|---|---|
| native (frozen `beh_rq`) | **0.153439** | 0.007450 | 0.046362 | 6,658 |
| candidate (curvature) | 0.150654 | 0.007000 | 0.044850 | 6,775 |
| co-occurrence control | 0.151219 | 0.006818 | 0.049284 | 6,787 |
| shuffled curvature control | 0.149847 | 0.006674 | 0.046765 | 6,798 |

| comparison | ΔP | 95 % CI | ΔN | ΔC |
|---|---|---|---|---|
| candidate vs native | **−0.002785** | [−0.005732, +0.000001] | −0.000450 | −0.001512 |
| candidate vs cooc | −0.000565 | [−0.003431, +0.002220] | +0.000181 | −0.004435 |
| candidate vs shuffled | +0.000807 | [−0.001938, +0.003755] | +0.000326 | −0.001915 |

SIDs: candidate `93415c67…` (collision 0.0451), cooc `ed60be77…`, shuffled `8cab00d4…`, native
`a4aae887…`.

## Verdict

* **M1 implementation**: PASS (real code path; codebook frozen; encoder-only gradients).
* **M2 off switch**: PASS (the coefficient 0 zeroes the term; the reference/identity tests).
* **M3 calibration**: PASS (training distribution only; frozen).
* **M4 activation**: PASS (the term runs from epoch 500 on the shared pair stream; the frozen
  percentiles/bounds are consumed; the aux gradient moves the encoder).
* **M5 primary**: FAIL — ΔP is negative (the CI's lower bound −0.00573; the upper bound 1.0e-6
  touches zero, no positive lower bound); N and C do decrease slightly, but the primary criterion
  is not met.
* **M5 controls**: FAIL — the curvature arm is indistinguishable from both matched controls
  (CI contains zero in both), so no curvature increment exists.

## Knowledge increment

The soft-consistency auxiliary (a one-sided JS penalty with curvature-percentile bounds) **does act**
on the partition (L2 distinct prefixes 6,658 → 6,775; C 0.0464 → 0.0449; N down 0.00045) but **does
not improve P**; its effect equals the co-occurrence and the shuffled-curvature controls. With #178
(contrast distance), #291 (positive weights), #293 (Sinkhorn cost), #292 (near-tie L1) and this issue
(L1 soft-consistency bounds), the curvature signal has now been tested in five distinct lawful
placements under the 2018 contract and never improves the measured objective; the behaviour baseline
(P 0.153439, R@10 0.1036) remains the frontier.

## Status

M1–M4 PASS, M5 FAIL. Closed as a **negative scientific result** per the issue's own closing rule.
