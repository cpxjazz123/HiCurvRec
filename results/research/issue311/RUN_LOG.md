# Issue #311 — RUN_LOG

## Freeze (2026-11-30)

* issue: #311; body sha `164dea45f6a9c065`; read-only analysis over the seven protocol-comparable
  2018 models of #308; traces from #310 / the five-piece backfill (identity + 0 mismatches verified).
* No retraining; no decoding changes; same 24,772 rows; beam 20.

## Results

* Step1 loss 48.91–63.39 %; survived 9.41–12.47 %; conditional L2 retention 0.3028–0.3431;
  conditional L3 0.6892–0.8406; hit|SID-in-final 0.8134–0.8310; forced-L1 hit 0.3747–0.5410.
* Spearman(R@10): step1 loss −0.214 (n.s.), L1 rank median −0.214 (n.s.), forced-L1 hit +0.750
  (p 0.052); Stage2 P −0.643, L2 retention −0.893; without the top model P and L2 retention
  both −1.0 (p 0.000).
* Paired vs dcb (user bootstrap): ΔR@10 CIs > 0 for all six; Δstep1 −0.006…−0.145; Δforced
  negative only for rq (−0.0486).
