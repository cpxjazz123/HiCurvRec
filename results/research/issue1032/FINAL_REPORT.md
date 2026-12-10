# 【图结构监督迭代】Final report — single-card K_geo conclusion freeze

No training, no Stage2/SID/Stage3/Stage4, no replay; no candidate tree or mechanism
code was modified. All numbers below are copied from the archived Phase 3/4/5
evidence; every `test_final.json` hash was re-verified against the file on disk
(7/7 match).

## Conclusion

**The v23 full-kernel K_geo is motif-dependent, not a universal mechanism.**

| motif | Phase 1 (Euclidean) | S_single | Phase 3 same-target | verdict | Phase 4 | Phase 5 |
|---|---:|---:|---:|---|---:|---:|
| m3 | 1,778 | 1,808 | **1,822** | **POSITIVE (+44 vs S_single)** | not run (early stop) | not run |
| ffl | 1,769 | 1,799 | 1,796 | PARTIAL (+27 vs Phase 1, 3 short of S) | not run | not run |
| wedge | 1,981 | 2,011 | 1,937 | NEGATIVE (−44) | not run | not run |
| m4 | 2,021 | 2,051 | 1,861 | NEGATIVE (−160) | not run | not run |
| recip | 2,136 | 2,166 | 1,802 | NEGATIVE (−334) | 1,786 (−350) | 1,742 (−394) |

Phase 3 is the clean same-target comparison and the only mechanism evidence.
Phase 2 mixed target lineages and is not used for a mechanism claim. Phases 4 and 5
stopped at recip under the pre-registered early-stop rule; the remaining motifs
were never run.

## Boundary and failure reasons

- **m3**: the kernel itself is effective (+44 over S_single, +14 over Phase 3's own
  Euclidean reference is not claimed; the +44 is against S_single).
- **ffl**: +27 over Phase 1 but 3 hits short of S_single; **not** promoted to a
  positive. No ffl-specific candidate was created.
- **wedge / m4**: applying the full kernel destroys the dominant retrieval
  structure; both fall below their Phase 1 baselines.
- **recip**: the k64 target has a near-degenerate spectrum (30 near-degenerate
  directions, 92.29% of spectral energy, only 2 separated directions at
  `REL_GAP_TOL=0.01`). Kernel reweighting cannot preserve the L1 assignment there.
  Phase 4 (top-8 spectral split) gave 1,786 and Phase 5 (degenerate protection)
  gave 1,742 — both worse than Phase 3's 1,802.
- **No further variants of this kernel**: no new strength/shape of the full kernel,
  no ffl-specific kernel. A future attempt must be a new first-segment mechanism
  implementation (no training) with a *different* hypothesis.

## Protocol actually used (single card)

- Stage2: `world_size=1`, micro-batch 1024 × accumulation 4 = global 4096, 1000
  epochs, seed 42, KMeans `random_state=42`.
- Stage3: single card, per-rank batch 1024, 150 epochs, seed 42, beam 20.
- Pre-run determinism gate for every formal run (Stage2 2×10-epoch, Stage3
  2×2-epoch); all gates passed.
- Stage3 test in `GENREC_COUNT_ONLY=1` mode: `test_final.json` + `layer_hits` only;
  no trace, no derived table, no predictions.
- No Stage4, no R2 upload, no replay, no multi-seed, no repeat run.
- `model/*.py` byte-identical to each Phase 1 baseline in every phase.
- Old four-card numbers are not compared; historical only.

## Paper-level wording

Use: "a curvature-kernel target transform that is beneficial on the tri-motif,
marginal on ffl, and harmful on wedge/m4/recip under a same-target comparison."

Do not use: "5/5 positive", "universal kernel", or any claim that the kernel
generalises across motifs.

## Evidence

`FINAL_SINGLE_CARD_SUMMARY.json` (per-motif Phase 1/2/3 numbers, verdicts,
S_single, layer hits, SID and `test_final` hashes, source SHA-256) plus the archived
`results/research/issue1019`, `issue1029`, `issue1030`, `issue1031` directories.
