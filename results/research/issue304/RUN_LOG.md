# Issue #304 — RUN_LOG

## Freeze (2026-11-29)

* issue: #304 `Stage2: compare curvature and co-occurrence sampling within frozen L1 difficulty strata`
* body: `results/research/issue304/ISSUE_BODY.md`, sha `7c74a79a6f57ea81`
* INFRA_MODE = `FROZEN`; the current framework; the 2018 dataset; Stage2 only; Stage3 forbidden.
* Training: **yes** — two 1000-epoch runs (the co-occurrence order vs the curvature order inside the
  same frozen difficulty strata); the #300 B and #302 results are historical references.

## Pre-registered rules (frozen before the runs)

* Pool: the #302 missed-retention pool (the training positives whose L1 prefixes differ under the
  frozen B SID, sha 5d232671…).
* Difficulty: from the frozen B checkpoint's L1 distances, the soft assignment p = softmax(−d²/T)
  with **T = the median of the per-item nearest-code squared distance on the training items**
  (frozen before the runs); the pair difficulty = 1 − Σ_codes min(p_i, p_j); the candidates' terciles
  define the strata (ties by the difficulty value; degenerate strata recorded).
* Budget: K = 4 extra positives per covered anchor, allocated round-robin across the strata (the
  non-empty strata first; the insufficient strata fall back to the next); the two arms share the
  strata, anchors, pool, matching, the per-stratum budget and the extra negatives item by item; only
  the in-stratum order differs (co-occurrence count vs the conditional BFS curvature percentile,
  HIGHER; missing curvature → the co-occurrence fallback).
* Frozen: init, seed, data order, the branch coefficient (#300's 0.0011375) and the loss.

## Acceptance (frozen)

* U1 the tables' integrity, the soft-assignment shapes, the temperature freeze, the off switch.
* U2 the branch's real path and the directional selection check.
* U3 the primary: the curvature group vs the co-occurrence group: overall P with the paired CI lower
  bound > 0; N/C not risen (#277, the 2018 population).
* U4 the strata diagnostics: the per-stratum repair rates on the independent validation positives
  (with coverage and CIs), the share of originally L1-shared positives broken apart, and the
  reconciliation of (new shared − broken) with the overall P change under the same statistic.

## Results

* S1 (cooc): P 0.151744 / N 0.007392 / C 0.048277; S2 (curv): 0.156104 / 0.007397 / 0.045757.
* S2 vs S1: dP +0.004360 CI [+0.001494, +0.007226] (PASS), dN +4.4e-6 CI [−3.9e-5, +5.1e-5]
  (FAIL by 4.4e-6), dC −0.002520 (PASS).
* Strata: low 8.880 % vs 8.708 % (S2 vs S1); mid ~0.0 %; high 0 %. Broken shared: 15.86 % vs
  18.45 % (100 fewer broken for S2).
* The first statistically significant positive P result from the curvature signal in the series.
