# Issue #1181 report: collision export and receipt semantics (no training)

## Export path

- `train_rqvae.py` now extends collisions with the existing deterministic
  `_extend_collisions` before `v63_export.build_item_sids`; L4 is assigned
  within each identical `(L1,L2,L3)` group, then the CLCS cell lock runs.
- New `tests/test_v63_collision.py` covers a real `9,477/9,922` collision
  sample: L4 extension is deterministic, four-code rows are unique, L1/L2 are
  unchanged and G1 passes.
- `stage2_head.json` / `graphcoord_head.json` now use `target.digest`
  (`92fd7ab3...`) as `target_digest`; `T_kappa` remains a separate
  `t_kappa_sha256` field.

## Receipts

- `completion_receipt.json` now records the actual `first_train.world_size`
  (single card -> 1), `gradient_accumulation_steps`, and the exact
  `git_commit` from `git rev-parse HEAD`.
- The historical #1180 receipt is annotated, not rewritten.

## Verification

Full candidate suite: **87 passed**, exit 0, 40.67s.
No Stage2/SID/Stage3/Stage4/R2 training, evaluation, tuning or replay.
