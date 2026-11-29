# Issue #292 — VERDICT

## Mechanism

Re-export the frozen `TIGER_2018_beh_rq` checkpoint (no training, no gradients). Fixed native L1
selection as the catalogue snapshot; for items whose nearest two L1 codes differ by
`gap <= tau` (tau = the 20th percentile of the training gap distribution = 0.00136257, 1,985
eligible), choose between the two codes by the mean conditional BFS curvature percentile over the
item's native training neighbours under each code (direction HIGHER, #291 study AUC 0.6962);
missing or tied scores keep the native code; L2/L3 recomputed from the final L1 residual by the
frozen argmin chain.

## Evidence (EXPORT_292.json, EVAL_292.json)

* **K1 identity**: the re-export reproduces the frozen native SID's triples bitwise (code level and
  full residual chain `True`).
* **Frozen parameters**: tau and the direction fixed from the training distribution before the
  evaluation; no gradients; checkpoint/SID hashes recorded.
* **Eligible / changed**: 1,985 eligible; candidate changed **178** items, shuffled control **189**,
  co-occurrence control **0** (the co-occurrence score never prefers the alternative code).
* **SIDs**: native `116f5cec…`, candidate `fdf91ebb…`, cooc `116f5cec…` (identical), shuffled
  `190cbd5d…`.

## Evaluation (2018 population, 24,772 rows; paired anchor bootstrap 2,000)

| arm | P | N | C | distinct L2 |
|---|---|---|---|---|
| native (frozen export) | **0.153439** | 0.007450 | 0.046362 | 6,658 |
| candidate (curvature) | 0.152026 | 0.007436 | 0.045757 | 6,653 |
| co-occurrence control | 0.153439 | 0.007450 | 0.046362 | 6,658 |
| shuffled curvature control | 0.152067 | 0.007457 | 0.045858 | 6,663 |

| comparison | ΔP | 95 % CI | ΔN | ΔC |
|---|---|---|---|---|
| candidate vs native | **−0.001413** | [−0.002706, −0.000040] | −0.000014 | −0.000605 |
| candidate vs cooc | −0.001413 | [−0.002706, −0.000040] | −0.000014 | −0.000605 |
| candidate vs shuffled | −0.000040 | [−0.001494, +0.001373] | −0.000021 | −0.000101 |

## Verdict

* **K6 (primary)**: FAIL — P significantly decreases (the CI upper bound is below zero).
* **K7 (increment over controls)**: FAIL — the curvature rule is statistically indistinguishable from
  the within-cell shuffled control; the co-occurrence control never moves a code, so it equals the
  native arm.
* **Implementation**: PASS (bitwise off switch, frozen parameters, the expected eligibility/changes).
* **Activation**: PASS (178 items changed by the curvature rule; a directed change moves them).
* **Downstream**: negative — the near-tie curvature resolution does not improve, and marginally
  damages, the L1 positive sharing; N and C improve slightly but by less than the shuffled control.

## Knowledge increment

The BFS curvature signal (AUC 0.696 on persistence) is **not actionable at the near-tie L1
selection** either: its effect is indistinguishable from a random within-cell reshuffle. With #178
(contrast distance), #291 (positive weights), #293 (Sinkhorn cost) and this issue (near-tie L1), the
curvature signal has now been tested in every lawful placement under the 2018 contract and never
improves the measured objective; the behaviour baseline (R@10 0.1036) remains the frontier.

## Status

C/K list: K1 PASS, K2 (frozen params) PASS, K4 PASS, K5 PASS, K6 FAIL, K7 FAIL, K8 PASS, K9 evidence
complete. Closed as a **negative scientific result** per the issue ("按真实结果结案").
