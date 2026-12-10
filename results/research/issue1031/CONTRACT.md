# Issue #1031 contract (Phase 5 second segment, ordered with early stop)

Locked implementation: `c8b1b8a7a5`. Order: recip → m4 → wedge → ffl → m3, one run
each, stop immediately on a negative result (< Phase 1 baseline).

| step | motif | Phase 1 | S_single | degen dim | degen energy |
|---|---|---:|---:|---:|---:|
| 1 | recip | 2,136 | 2,166 | 30 | 0.9229 |
| 2 | m4 | 2,021 | 2,051 | 19 | 0.3081 |
| 3 | wedge | 1,981 | 2,011 | 21 | 0.4093 |
| 4 | ffl | 1,769 | 1,799 | 23 | 0.6941 |
| 5 | m3 | 1,778 | 1,808 | 23 | 0.6592 |

Protocol: single card; Stage2 micro-batch 1024 x accum 4 = global 4096, 1000 epochs,
seed 42; Stage3 per-rank 1024, 150 epochs, seed 42, beam 20;
`GENREC_COUNT_ONLY=1`; determinism gate before each run; no Stage4/R2/replay;
no repeat run or multi-seed.

Acceptance: ordered execution with negative stop; per-run gate PASS;
`PHASE5_RESULTS.json` with stop position; `model/*.py` zero diff; degenerate
dimension/energy and fallback rows disclosed.

INFRA_MODE: FROZEN.
