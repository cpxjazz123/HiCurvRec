## #314 — result: stop-gradient avoids the collapse; the aux accuracy is unchanged

One stop-gradient arm (`stage2_9d8d038e…`) from #312's curvature protocol; control = #312 auxC.

| measure | auxS (stop-gradient) | auxC (gradient control) |
|---|---|---|
| **SID P / N / C** | **0.146456 / 0.006753 / 0.042330** | 1.0 / 1.0 / 0.972889 |
| L1 occupancy (distinct / max share) | 186 / 0.0186 | 1 / 1.0 |
| aux head held-out L2 Top-1 | 0.23102697 | 0.23102697 (identical) |
| paired difference | **0.0** (CI [−0.0010, +0.0010]) | — |

* **No collapse**: epoch 400 collision 0.0995 (L1 90), 500: 0.0951 (L1 100), 550: 0.1152 (L1 157);
  final C = 0.0423 — the native reference range. The pre-registered prediction (no collapse, aux
  Top-1 ≈ 0.2310) holds.
* The aux head's held-out accuracy is **identical** across the two arms: its prediction is driven
  by the given L1 condition, not the encoder representation — the encoder coupling never helped the
  aux task, it only destroyed the SID.
* The ablation confirms #313's hypothesis (encoder coupling = necessary cause of the collapse). The
  stop-gradient is not claimed as an SID/decoding improvement; the healthy SID's real L2 beam and
  R@10 remain **untested** (no Stage3). Tests: gradient isolation/head update/native path 3/3.
* Limits: the 520 checkpoint is missing; one seed per arm.

Evidence: `results/research/issue314/{EVAL_314.json,patch_k314.py,eval_314.py,tests/}`.
