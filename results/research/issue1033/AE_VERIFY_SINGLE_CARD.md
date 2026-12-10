# AE verification (single card, read-only)

No training, no Stage2/SID/Stage3/Stage4, no replay. Everything below reads
archived artifacts.

## One command

```bash
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
  results/research/issue1033/verify_evidence.py
```

It reads `results/research/issue1032/FINAL_SINGLE_CARD_SUMMARY.json`, then for each
archived `test_final.json` (7 total: Phase 3 × 5, Phase 4 × 1, Phase 5 × 1):

1. recomputes its SHA-256 and compares it with the archived value;
2. recomputes `hits@10 = round(test_recall@10 × n_eval)` and compares it with the
   archived `hits_at_10`;
3. asserts `stage3_count_only == true`, `predictions == null`,
   `stage3_world_size == 1`.

Writes `results/research/issue1033/AE_VERIFICATION.json` and exits non-zero on any
mismatch. Current result: **7 checked, 0 failures, PASS**.

## Archived evidence

| artifact | path |
|---|---|
| final summary | `results/research/issue1032/FINAL_SINGLE_CARD_SUMMARY.json` |
| final report | `results/research/issue1032/FINAL_REPORT.md` |
| Phase 3 results | `results/research/issue1019/PHASE3_RESULTS.json` |
| Phase 4 results | `results/research/issue1029/PHASE4_RESULTS.json` |
| Phase 5 results | `results/research/issue1031/PHASE5_RESULTS.json` |
| Phase 5 diagnosis | `results/research/issue1030/DIAGNOSIS.md` |
| AE verification | `results/research/issue1033/AE_VERIFICATION.json` |

Per-motif `test_final.json` paths and hashes are in `AE_VERIFICATION.json`
(`records[].path`, `records[].sha256`).

## Protocol actually used

- Stage2: `world_size=1`, micro-batch 1024 × accumulation 4 = global 4096,
  1000 epochs, seed 42, KMeans `random_state=42`.
- Stage3: single card, per-rank batch 1024, 150 epochs, seed 42, beam 20.
- Pre-run determinism gate for every formal run (Stage2 2×10-epoch, Stage3
  2×2-epoch); all gates passed.
- Stage3 test in `GENREC_COUNT_ONLY=1`: `test_final.json` + `layer_hits` only.
- No Stage4, no R2, no replay, no multi-seed, no repeat run.
- `model/*.py` byte-identical to each Phase 1 baseline.
- Old four-card results: historical only, excluded from all verdicts.

## Stop rule

No further variants of the `v23` full kernel (no strength, shape or subspace
changes). Any future work must open a **new first-segment mechanism implementation
issue** with a different hypothesis; this line does not continue.
