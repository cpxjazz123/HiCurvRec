# Issue #807 — Stage3 record

## Protocol

- Stage3 trainer: `stage3_T5Train/train_HG-Rec.py`
- Trainer SHA-256: `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf`
- Issue's original frozen trainer SHA: `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` (superseded by the current repository trainer; deviation recorded).
- Launch mode: single-GPU branch.
- `batch_size=1024` per process, `global_train_batch=1024`, `infer_size=512`.
- `NUM_EPOCHS=150`, `SEED=42`, `BEAM_SIZE=20`, `NO_EVAL=True`, `SKIP_TEST=False`.
- Generation: `Dec-07-2026_17-16-44`.
- SID collision gate: `0.07851239669421484 < 0.40` (pass); diagnostics warned `quant_error=0.0313` and `effective_rank=20.74`.

## Test result

Generation `Dec-07-2026_17-16-44`, final test on 24,772 users:

| metric | value |
|---|---:|
| `test_R@5` | 0.058251251412885514 |
| `test_R@10` | 0.0700387534312934 |
| `test_NDCG@5` | 0.05000590270901291 |
| `test_NDCG@10` | 0.05378245444749043 |

- Stage3 checkpoint SHA-256: `3e1c82adb56c09728a162e6533c41e73bdf7510ac80cb19009f667b5de1262c9`
- In-test `decode_trace.npz`: 24,772 rows, `rank_mismatches=0`, `r10` matches the final record.
- `test_R@10 = 0.0700 > 0.065` (the current §25 adoption bar; recorded, not an alignment condition).
- `stage3_completed_epochs=150`, `NO_EVAL=True`, `SKIP_TEST=False`, beam 20.
- Deviations from the issue's original frozen protocol: trainer SHA-256 is the current repository
  trainer `8361...` (not `a078...`), and the single-card branch ran `batch_size=1024` per process
  (global 1024) instead of 4096; both are recorded here rather than silently aligned.
- Stage4 audit: `PASS` (`archive_ready=true`).
- R2 archive: `r2:genrec/419/` (six entries; ledger `results/research/issue139/r2_ledger.json`).
