# Issue #664 verdict - Stage2 determinism

## Stage2 SID results

| run | code state | SID sha256 |
|---|---|---|
| R-1 | deterministic flags, TF32 high | `3ee71e23…` |
| R-2 | same | `08f6c31e…` |
| R-3 | + TF32 off, NCCL Ring/Simple | `62bfd74f…` |
| R-4 | same | `e200b506…` |
| R-5 | + AdamW foreach=False | `241d0481…` |
| R-6 | same | `e8a3e704…` |
| R-7 | + one DDP bucket / bucket view | `138e596d…` |
| R-8 | same | `71491728…` |

All pairs differ. **SID is not stable**.

## First divergence
Epoch 1 loss is bit-identical (`0.0005199346245111277`); epoch 2 differs by `4.85e-12` in the printed loss (`0.0005188105812218662` vs `0.0005188105860725045`). Divergence therefore begins at the first optimizer update, not initialization or data order.

## Probes
- Embedding backward repeated 5×: bit-identical.
- Dense matmul + backward repeated 5×: bit-identical.
- NCCL all_reduce 4 ranks twice: bit-identical.
- Toy 4-rank DDP + AdamW 3 steps twice: bit-identical.
- No `use_deterministic_algorithms(True)` error was raised.

The residual is therefore inside the real trainer's multi-bucket DDP/optimizer path; forcing one 512 MB bucket and `gradient_as_bucket_view` did not remove it.

## Stage3 residual (same SID)
A: `2,328`; B: `2,289`; delta `39` hits; gained 302 / lost 263 rows. Stage3 remains non-deterministic too, but the Stage2 SID drift is the larger source.

## Timing
Stage2 one run ≈ 100 s (vs #653 ≈ 50 s, about 2×); Stage3 one run ≈ 330 s. The determinism flags did not stabilize SID.

## Recommendation
Do not merge these switches into the candidate template as a determinism guarantee. Gate B remains `2,237` from #653. A separate investigation of the real trainer's DDP reduction/optimizer path is required.
