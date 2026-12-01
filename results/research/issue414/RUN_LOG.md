# Issue #414 - bridge-load weighted L2 initialization

- Candidate `TIGER_2018_graphbridge_rq` copied from local GraphCoord baseline.
- Bridge target: 9892 training items; radius-2 induced neighborhoods, Tarjan bridges;
  `bridge_load = incident bridges / max(degree,1)`. Target `9da98ea5...`; 59 nonzero,
  mean 0.0025036, max 1.0.
- L2 initialization: L1 normal; L1 residual -> weighted KMeans (`1+bridge_load`,
  random_state=42); L3 normal. Receipt `bridge_init.json` records target/train/weight hashes,
  L2 codebook SHA, weight range, KMeans seed and residual order.
- Stage2 run `stage2_05f45cbe7804450184a4bfddf98c3bec`, completion receipt status completed,
  collision 0.034166; Stage3 admission passed (0.0342 < 0.40).
- Stage3 `Dec-02-2026_01-23-54`: R@10 0.0931697077, below GraphCoord 0.1029388019.
- `decode_trace.py` refused: replay disagreed on 989 archived ranks. R2 upload was not attempted
  without the required trace; this is recorded as an evidence gap.
- No behavior pairing, no validation/test graph signal.
