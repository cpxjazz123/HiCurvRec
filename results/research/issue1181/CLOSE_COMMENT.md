## #1181 repairs complete (Stage-2 only, no training)

- Collision export: deterministic `_extend_collisions` before the CLCS cell
  lock; real 9,477/9,922 collision sample yields 9,922 unique four-code rows
  with L1/L2 frozen and G1=0.
- Head receipts: `target_digest` now uses the T63 target digest; `T_kappa`
  remains a separate field.
- Completion receipt now records actual single-card `world_size=1`,
  `gradient_accumulation_steps=4`, and exact `git_commit`.
- Historical #1180 failed run annotated without changing its metrics.
- Full candidate suite: **87 passed**, exit 0, 40.67s.
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation.
