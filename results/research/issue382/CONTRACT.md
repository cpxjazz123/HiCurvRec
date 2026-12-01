# Issue #382 CONTRACT — two-level hard-code graph-coordinate supervision

## 1. Target and heads

The frozen #378 target `coords` [9922,32] and `valid` mask are reused unchanged, with its graph sha,
content digest and row-recompute check. Two independent linear heads read public hard-quantized vectors:

```
final:       phi32 = q_L1 + q_L2 + q_L3           (the public quantized tensor, existing STE)
             pred32 = W32 phi32 + b32

intermediate: phi16 = z + stopgrad(q_L1 + q_L2 - z) = q_L1 + q_L2 numerically
              pred16 = W16 phi16 + b16              (target = coords[:, :16])
```

The indices are the ones returned by the same public forward (`tokens[:,0]`, `tokens[:,1]`); no new
assignment, residual or Sinkhorn call is introduced. The intermediate head's backward path is the single
encoder STE term `z + stopgrad(...)`.

## 2. Loss

For valid rows only, FP32 Huber with delta=1, mean over valid rows and components. With
`alpha = clip((epoch-500)/500, 0, 1)`:

```
L_aux = 0.015 * alpha * Huber(final_head(phi32), coords32)
      + 0.005 * alpha * Huber(inter_head(phi16), coords16)
```

The total auxiliary cap is 0.02 (0.015 + 0.005); the target is stop-gradient. The public reconstruction,
quantization loss, Sinkhorn, codebooks, SID budgets and export are unchanged.

## 3. Training / evidence

- Four-card DDP, 1024 per rank, accumulation 1, global 4096, seed 42, 1000 epochs, KMeans random_state=42.
- Both heads are in the existing optimizer; per-step head gradients are averaged across ranks.
- Both heads are saved after the final RQ-VAE checkpoint, bound to the target digest, checkpoint state-dict
  sha and run id; Stage3/SID inference ignores them.
- Required tests: `tests/test_graphcoord2.py` (intermediate equals code sum; target swap isolation; both
  head/encoder gradients; zero weight) and the #378 regression suite; real-data module checks and a 4-rank
  smoke; reload verification of both heads.
