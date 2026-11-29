# Issue #298 — VERDICT (direction hold-out not met; the training admission is not taken)

## What was tested

The branch's pos/neg direction must be validated on an in-training time hold-out before any training
run (issue §3: "用训练内时间留出来验证正负方向… 留出证据不足时报告假设未通过或阻塞"). Study: per
user the training rows split 50/50; the early half builds the graph; the late half supplies the
persistence label for each early anchor's graph neighbours (excluding the observed pair). Roles:
triangle (a common triangle with the anchor), wedge (degree ≥ 2, no triangle), chain (degree 1). The
pre-registered gate: the AUC (triangle predicted positive vs chain predicted negative) ≥ 0.55 with
the bootstrap 95 % CI lower bound > 0.50.

## Results (`STUDY_298.json`)

| role | pairs | persisted | persistence rate |
|---|---|---|---|
| triangle | 48,062 | 3,801 | **7.91 %** |
| wedge | 58,484 | 548 | 0.94 % |
| chain | 555 | 8 | 1.44 % |

* **Role direction (the pre-registered gate)**: AUC triangle-vs-chain **0.5323**, 95 % CI
  [0.5266, 0.5368]. The CI excludes 0.5 (a real ordering) but the point estimate and the CI lower
  bound are **below the frozen 0.55 threshold** → **gate NOT met**.
* **Curvature increment within the ambiguous wedge class**: 23,024 pairs with a defined percentile
  (375 persisted); AUC_high **0.4993**, 95 % CI [0.4702, 0.5296] — no increment (the direction is
  not even established inside the wedge class).

## Interpretation

The structural persistence rate does differ strongly across the roles (7.9 % vs 0.9–1.4 %, a ~5.5×
ratio), but the pre-registered ranking metric (the pooled AUC with the frozen 0.55 threshold) is not
met: the triangle class is the majority and the AUC is compressed by the class imbalance. Within the
only class where the curvature could add information (the wedge), the curvature percentile is
indistinguishable from chance (0.499). The mechanism's premise — a topology-role pos/neg direction
strong enough to support the additional branch — is **not supported** by the hold-out under the
pre-registered gate.

## Consequences

* **Specification report**: the branch is implementable (an independent sampler stream and softmax
  denominator; the native path untouched), but the direction evidence does not justify the training
  admission.
* **Activation report**: not run (no training admission by design).
* **Downstream report**: not tested (P/N/C on the new arms is not produced; the native baseline
  remains the reference).
* **Uncertainty**: the rate ratio (7.9 % vs 1.4 %) is a genuine structure signal that the pre-
  registered AUC gate discards due to the class imbalance; if a future issue pre-registers a
  rate-ratio or a balanced-sampling statistic instead, the topology branch could be revisited. The
  curvature increment within the wedge class is absent regardless.

## Status

Direction hold-out gate **FAIL** → the hypothesis is reported **not supported**; no training
admission. Closed per the issue's own rule.
