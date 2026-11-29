# Issue #314 — VERDICT

## Implementation and activation

* One stop-gradient arm `TIGER_2018_auxS_rq` (`stage2_9d8d038e…`) from #312's curvature protocol;
  the auxiliary input is detached. Tests (3/3): the aux gradient reaches neither the encoder nor the
  codebook; the head still updates; the native path keeps its encoder gradient.
* Checkpoints retained at epochs 400/500/550 + final (520 missing; noted).

## Observable effect

| measure | auxS (stop-gradient) | #312 auxC (gradient control) |
|---|---|---|
| **SID P / N / C** | **0.146456 / 0.006753 / 0.042330** | 1.0 / 1.0 / 0.972889 |
| L1 occupancy (distinct / max share) | 186 / 0.0186 | 1 / 1.0 |
| L2 / L3 occupancy | 247 / 256 | 5 / 142 |
| aux head held-out L2 Top-1 | 0.23102697 (Top-3 0.3936, Top-5 0.4823, Top-10 0.6270) | 0.23102697 (identical) |
| paired Top-1 difference (stop − gradient) | **0.0** (CI [−0.0010, +0.0010]) | — |

* **No collapse**: at the activation window the trajectory stays healthy — epoch 400 collision
  0.0995 (L1 90), 500: 0.0951 (L1 100), 550: 0.1152 (L1 157); the final SID C = 0.0423, in the
  native reference range (base 0.0825, rgeo 0.0461, brLH 0.0432).
* **The auxiliary accuracy is unchanged** (0.2310, identical to the gradient arm): the head's
  held-out prediction is driven by the given L1 condition, not by the encoder representation, so
  the encoder coupling was never contributing to the aux task — it only damaged the SID.

## Interpretation

* The ablation **confirms the #313 hypothesis**: the encoder coupling is the necessary cause of the
  SID collapse; with the stop-gradient the codebook keeps its diversity while the auxiliary head's
  held-out accuracy is exactly preserved. The stop-gradient does **not** claim an SID or decoding
  improvement — the SID is merely healthy again.
* #311 reconciliation: the healthy SID's real conditional-L2 beam behavior and R@10 are **untested**
  (no Stage3 was run; the collapsed #312 SIDs cannot be used either). The up-stream collapse
  condition is now isolated; the downstream question remains open.
* Remaining evidence limits: the 520 checkpoint is missing; the aux head's L1-only behavior is
  inferred from the identical predictions across two different encoders; a single seed per arm.

## Artifacts

`patch_k314.py`, `eval_314.py`, `tests/test_stopgrad_314.py`, `EVAL_314.json`; SID metrics record at
`results/stage2_RQ-VAE/TIGER_2018_auxS_rq/stage2_metrics/<sha>.json`.
