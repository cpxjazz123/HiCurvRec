## #324 — result: sibling-L2 negatives improve the held-out conditional-L2 probe (main criterion met)

Two arms (frozen positives; only the extra negatives differ): sibS = same-L1/different-L2 sibling
negatives (7,764/9,885 rows; 3 fallback), sibC = the original #304 negatives. Tests 2/2; SIDs
healthy (sibS P 0.148716/N 0.006430/C 0.042733, occupancy 195/251/256; sibC 0.153197/0.007310/
0.047168, 184/244/256).

| metric | sibS | sibC |
|---|---|---|
| Top-1 | **0.246165** | 0.236234 |
| Top-10 | 0.676490 | 0.673987 |
| MRR | **0.383420** | 0.376048 |
| mean rank | **9.127** | 9.574 |

**Paired MRR (sibS − sibC) = +0.007373, 95 % CI [+0.003732, +0.011125]** — the lower bound is
above zero, so the pre-registered main criterion is met. The sibling-negative prioritization
measurably improves the SID's held-out conditional-L2 predictability with a healthy codebook and
comparable P/N/C.

This is a probe result on the SID's own labels, **not** a Stage3 decoding gain; the new SIDs are
marked **untested** (no Stage3 run). A follow-up Stage3 on the sibS SID would be the next step.
Evidence: `results/research/issue324/{EVAL_324.json,VERDICT.md,TABLES_324.json,tests/}`.
