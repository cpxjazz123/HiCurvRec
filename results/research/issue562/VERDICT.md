# Issue #562 verdict — CurvQuantRQ

## Verdict

**COMPLETED (negative, fault-free implementation; SID gate rejected).** The endogenous
curvature quantizer trained for the full 1000 epochs, but its codebook collapsed and the
mandatory SID gate refused the export. Per the issue's explicit rule, Stage3 was not
started and no gate bypass was used.

| gate | result |
|---|---|
| Stage2 run | `stage2_85da1fe687844fdfb4c712ff35b828c4`, 4 ranks, 1000 epochs |
| SID | `ebc4495e8f2797e3dae61bc7be7bd2e9992ee0e03a678b9a3d42bb083fff9218` |
| three-level collision | **0.96049184** (limit 0.40) — **REJECTED** |
| L1 / L2 / L3 unique | `1 / 35 / 102` |
| raw unique | `389 / 9,922` |
| final alpha | `[1.29761, 1.35472, 1.30583, 1.31523]` |
| final curvatures | `[0.68889, 0.70013, 0.69057, 0.69248]` |
| alpha max rank difference | `0.0` |
| quant_error / effective_rank | `NOT_AVAILABLE`: the gate returned before vector measurement |

No Stage3, Stage4, or R2 archive was produced: the issue requires a SID-gate rejection to
stop the chain.

## Acceptance checklist

| item | status | evidence |
|---|---|---|
| C1 provenance / core identity | PASS | `PROVENANCE.json`; `graphcoord.py`, `graphwedge.py` identical to #501 |
| C2 internal curvature selection/residual | PASS | `curvquant.py`; `RQLayer.alpha`; zero-curvature tests |
| C3 tests / mutation / four-rank smoke | PASS | 41 tests pass; `ALPHA_MOVED=True`, `alpha_max_rank_diff=0.0` |
| C4 target identity/coverage | PASS | frozen #501 target; coverage `0.9990929248` |
| C5 Stage2 1000 epochs, four ranks | PASS | completion `exit_code=0`, epoch 1000, 4-rank receipt |
| C6 SID gate | **FAIL** | `allow=false`, collision `0.96049184`; stopped as required |
| C7 Stage3 | NOT_RUN | prohibited after gate rejection |
| C8 Stage4/R2 | NOT_RUN | requires Stage3 |
| C9 report | PASS (negative) | this verdict; no gate bypass |

## What was implemented

- Four learnable signed block curvatures `c_k = 0.8 tanh(alpha_k)`, initialized at zero.
- Product-geodesic codeword selection over four 8-d blocks, with the same block-RMS
  normalization as the closed curvature targets.
- Möbius residual recursion `s log((-exp(e/s)) ⊕ exp(r/s))`; at `alpha=0` it is exactly
  the #501 Euclidean residual, and the zero-curvature quantizer matches the baseline
  Euclidean path.
- Frozen #501 Euclidean graph readout/target, no `beh` pairs, no new target file.
- Curvature evolution and `alpha_max_rank_diff` recorded in the metrics/head metadata.

## Diagnosis

The run evolved all four curvatures to approximately `0.69`, but the L1 codebook collapsed
to a single code and only 389 of 9,922 items retained distinct three-code SIDs. This is an
actual mechanism instability, not a gate or export defect: the implementation passed the
zero-curvature equivalence and gradient tests, but the learned curvature state drove the
quantizer into collapse. H26 is refuted; H25 and H27 are inconclusive because the gate
stopped before any Stage3 L2 measurement.

## What was not done

Stage3, Stage4, and R2 are intentionally absent. The issue explicitly says that a rejected
SID gate must stop the chain; running Stage3 with `waive_collision` would violate that
acceptance clause. No seed, ablation, or baseline retraining was performed.
