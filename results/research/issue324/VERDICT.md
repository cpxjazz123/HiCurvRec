# Issue #324 — VERDICT

## Implementation and activation

* Two arms from the frozen baseline (`TIGER_2018_beh_rq`) + the independent item-contrast branch
  (frozen positives from #304; workspace tables differ only in the extra negatives): sibS =
  same-L1/different-L2 sibling negatives (7,764/9,885 rows replaced, 3 fallback); sibC = the
  original #304 negatives. Everything else frozen (coefficient 0.001, init, data order, codebook,
  Sinkhorn cost, export). Tests 2/2 (tables + the branch's real path).
* SIDs healthy, no collapse: sibS P 0.148716 / N 0.006430 / C 0.042733 (occupancy 195/251/256);
  sibC P 0.153197 / N 0.007310 / C 0.047168 (184/244/256).

## Probe result (fixed protocol, held-out, true L1 given, own-SID labels)

| metric | sibS | sibC (control) |
|---|---|---|
| Top-1 | **0.246165** | 0.236234 |
| Top-3 | 0.424592 | 0.419264 |
| Top-5 | 0.530882 | 0.525149 |
| Top-10 | 0.676490 | 0.673987 |
| MRR | **0.383420** | 0.376048 |
| mean rank | **9.127** | 9.574 |

**Paired MRR difference (sibS − sibC) = +0.007373, 95 % CI [+0.003732, +0.011125] — the lower
bound is above zero: the pre-registered main criterion is met.**

## Interpretation

* Prioritizing sibling-L2 negatives (same L1, different L2) measurably improves the held-out
  conditional-L2 predictability of the exported SID (+0.0074 MRR, +1.0 pp Top-1, −0.45 mean rank)
  relative to the matched control, with the codebook healthy and P/N/C comparable (P −0.0045,
  C −0.0044 vs control).
* This is a **probe** result on the SID's own labels — it is not evidence of Stage3 decoding
  improvement; the new SIDs have no bound Stage3 record and are marked **untested** (no Stage3
  run). The #323 per-token evidence motivated the design but is not downstream evidence either.

## Status

Main acceptance passes (probe). Stage3 untested; follow-up would be to run Stage3 on the sibS SID
under the frozen protocol when the owner wishes.

Artifacts: `branch_table324.npz`, `TABLES_324.json`, `patch_k324.py`, `eval_324.py`,
`tests/test_tables_324.py`, `EVAL_324.json`; SID metrics records under
`results/stage2_RQ-VAE/TIGER_2018_sib{S,C}_rq/stage2_metrics/`.
