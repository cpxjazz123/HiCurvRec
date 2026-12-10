# Issue #1019 report — Phase 3 second segment

Same-target Phase 3, five motifs, one full Stage2→SID→Stage3 run each. Locked
implementation `1a0142e033`; single card; Stage2 1000 epochs (micro-batch 1024 x
accum 4 = global 4096, seed 42); Stage3 150 epochs (per-rank 1024, seed 42,
beam 20); `GENREC_COUNT_ONLY=1`; no Stage4/R2/replay.

## Headline (24,772 test rows)

| motif | hits@10 | Phase 1 | S_single | R@10 | R@5 | NDCG@10 | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| wedge | 1937 | 1981 | 2011 | 0.078193 | 0.063782 | 0.058806 | NEGATIVE |
| m4 | 1861 | 2021 | 2051 | 0.075125 | 0.062651 | 0.058531 | NEGATIVE |
| m3 | 1822 | 1778 | 1808 | 0.073551 | 0.060673 | 0.055902 | POSITIVE |
| recip | 1802 | 2136 | 2166 | 0.072743 | 0.061037 | 0.056134 | NEGATIVE |
| ffl | 1796 | 1769 | 1799 | 0.072501 | 0.059866 | 0.054879 | PARTIAL |

`S_single` = `hits@10` at the same target lineage under the signed single-target
phase; the fluid number here is the only comparison that isolates the kernel.

## Verdicts
- **POSITIVE**: m3 (`1,822 ≥ 1,808`).
- **PARTIAL**: ffl (`1,769 < 1,796 < 1,799`).
- **NEGATIVE**: wedge (`1,937 < 1,981`), m4 (`1,861 < 2,021`), recip (`1,802 < 2,136`).

The same-target kernel is not uniformly beneficial: only the tri-motif (m3)
clears S_single. Wedge, m4 and recip are below their Phase 1 Euclidean numbers,
so the kernel is harmful on those motifs under this clean target lineage.

## Per-motif details
| motif | SID SHA-256 | checkpoint SHA-256 | L1/L2/L3/full hits | L1 first-loss | L2|L1 | L3|L2 |
|---|---|---|---|---|
| wedge | `3376efec30c44506` | `e71f1c07b8b7a750` | 9856/3155/2439/1937 | 14916 | 0.3201 | 0.7731 |
| m4 | `f81bd8f687c7cffd` | `d581e3f21c869b36` | 9700/3113/2372/1861 | 15072 | 0.3209 | 0.7620 |
| m3 | `cd6dfe800b4b42ab` | `417c0a218bb6b4ba` | 10442/3061/2397/1822 | 14330 | 0.2931 | 0.7831 |
| recip | `01c8e0bfa8398603` | `90554aca76abf008` | 9849/2884/2274/1802 | 14923 | 0.2928 | 0.7885 |
| ffl | `0a404a599ee66c08` | `c574931ec26b74a2` | 9882/3030/2336/1796 | 14890 | 0.3066 | 0.7710 |

## Protocol integrity
- Stage2 determinism gate PASS for all five; Stage3 pre-run gate PASS for all five.
- Every accepted `test_final.json` has `stage3_count_only=true`, `predictions=null`,
  and no `decode_trace*` or `predictions/` artifacts.
- `model/*.py` byte-identical to each Phase 1 source; no mechanism, hyperparameter,
  protocol or evaluation-set change.
- Invalid attempts (non-COUNT_ONLY, non-COUNT_ONLY daemon, PER_USER_DUMP conflict)
  are listed in `RUN_LOG.md` and excluded; they produced no reported result.
- No Stage4, R2 upload, or replay was run.

## Evidence
`PHASE3_RESULTS.json` (hits/R@10/R@5/NDCG/layer_hits/SID/guard/test_final path),
`SID_METRICS.json`, `SID_GUARDS.json`, `TARGET_LINEAGE.json`, `PROVENANCE.json`.
