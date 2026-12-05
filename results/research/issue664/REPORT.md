# Issue #664 report

Stage2 determinism was **not** achieved: eight same-config runs produced eight different SIDs (`3ee71e23`, `08f6c31e`, `62bfd74f`, `e200b506`, `241d0481`, `e8a3e704`, `138e596d`, `71491728`). First divergence is epoch 2 after the first update; epoch 1 loss is identical. Isolated embedding/matmul/NCCL/DDP probes are deterministic, so the residual lies in the real trainer's multi-bucket DDP/optimizer path and survives one-bucket + `gradient_as_bucket_view`.

Stage3 residual on one fixed SID: `2,328` vs `2,289`, delta `39` hits (302 gained / 263 lost). Stage2 single-run time ≈100 s (about 2× #653); Stage3 ≈330 s. Do not merge the determinism switches as a guarantee; keep gate B at `2,237`.
