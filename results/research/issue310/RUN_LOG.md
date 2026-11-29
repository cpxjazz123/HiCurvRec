# Issue #310 — RUN_LOG

## Freeze (2026-11-30)

* issue: #310 `Analysis: replay archived 2018 Stage3 checkpoints and trace beam-search failures`
* body sha `6e5ec37f16b0067e`; read-only replay; no retraining, no checkpoint/SID/decoding changes.
* Models: beh_rq/dcb68899 (H) and brLH_rq (L); the archived test_final config, SIDs, and HG_Rec
  checkpoints; 24,772 rows; beam 20; infer batch 512; bf16.

## Verification

* Replay reproduces the archived per-sample target_rank exactly: hit mismatches 0, rank
  mismatches 0 for both models; replay R@10 == published.
* Traces (`TRACE_*.npz`): per-sample L1/L2/L3 vocab rank, survival by stage, SID-in-final rank,
  replay/exact item rank, forced-first-token hit.

## Results

* Stage shares: step1 48.91 %/57.54 %, step2 33.72 %/29.45 %, step3 4.02 %/3.12 %, final merge
  0.88 %/0.44 %; survived 12.47 %/9.45 %. Log-gap decomposition: step1 67 %, step2 37 %.
* Item level: hit | SID in final 20 = 83.1 %/82.8 %; SID absent → 0 hits; fallback hits 0.
* Forced-true-L1: 49.24 % vs 45.68 % (gap widens to +3.56 pp).
