# Issue #1181 - v63 collision export, single-card receipt and target digest

## Fixed

1. **Collision export path:** the L4 extension runs before the CLCS cell lock.
   `_extend_collisions` assigns one deterministic L4 value inside each
   `(L1,L2,L3)` collision group; the cell lock preserves that suffix multiset.
   Tests cover a 5,191/9,922 synthetic collision sample and the host Phase-1
   sample, checking four-code uniqueness, frozen L1/L2 and G1=0.
2. **Completion receipt:** the worker now reads protocol fields from the
   trainer's `train_start` record, not the GPU probe:
   `world_size=1`, `batch_size_per_rank=1024`,
   `gradient_accumulation_steps=4`, `global_batch_size=4096`; it also records
   the exact git HEAD.
3. **Target digest:** `stage2_head.json` and the module summary now use
   `target.digest`, not `target.tk_sha` (`92fd...` is the target identity;
   `027b...` is `T_kappa`).
4. **Historical #1180 receipts:** annotated without changing any run metric;
   `RECEIPT_CORRECTION.md` identifies the pre-`0a0cdde52` source snapshot and
   the old receipt fields.

## Verification

| check | result |
|---|---|
| targeted v63 tests | `22 passed in 16.99s` |
| completion receipt tests | `4 passed in 0.20s` |
| full candidate suite | `97 passed in 52.10s` |
| `model/*.py` diff | none |

No training, Stage2 launch, Stage3/4/R2, replay, rerank or postprocess was run.
