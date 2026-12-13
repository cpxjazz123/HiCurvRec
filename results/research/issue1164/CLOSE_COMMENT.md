Issue #1164 completed with a valid negative.

- Stage2 `stage2_3a6b5a07bf5543f583b08d8ab3032dce`: 1000 epochs, single card,
  G1 `0/0`, G2 L1/L2 Jaccard `1.0`, L3 collision `0.1854464826`.
- Stage3: 150 epochs, `COUNT_ONLY=True`, `full=1,636`, `R@10=0.0660423058`;
  layer hits L1=9,411, L2=2,645, L3=2,478.
- Falsifier: L1 `9,411 < 11,604` -> `V61_PREFIX_LEAK`; full also below
  Phase-1 `2,136`. Classification: **NEGATIVE_VALID**.
- No Stage4/R2, rerank, replay, multi-seed run, or tuning.
