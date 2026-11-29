# Issue #314 — RUN_LOG

## Freeze (2026-11-30)

* issue: #314; body sha `ed79f825988818b2`; one stop-gradient arm from #312's curvature protocol
  (aux input detached; head trains; native encoder gradient, main branch, curvature weights, frozen
  labels, activation timing, coefficient, init, seed, data order, codebook updates, SID export,
  Sinkhorn cost unchanged). Control: #312's curvature gradient arm `stage2_35729a25…`.
* Pre-registered prediction: the stop-gradient avoids the SID collapse while the aux head's
  held-out L2 Top-1 stays ≈0.2310; the ablation tests whether the encoder coupling is necessary,
  not that the stop-gradient improves the SID or real decoding.
* Checkpoints retained at epochs 400/500/520/550 + the final export.

## Verification plan

* Pre-training (fixed batch): aux head gradient nonzero; aux gradient to encoder/codebook zero;
  native gradient normal.
* Post-training: P/N/C via the #277 evaluator on the same SID, L1 occupancy, max bucket share,
  hashes; the aux head's held-out L2 Top-1 with paired uncertainty vs 0.2310.
* #311 reconciliation: the ablation validates only the upstream collapse condition; the new SID's
  L2 beam and R@10 are marked untested.
