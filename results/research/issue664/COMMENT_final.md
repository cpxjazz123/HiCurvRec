## #664 closed: Stage2 determinism NOT achieved after eight runs

- Eight same-config runs produced eight different SIDs: `3ee71e23, 08f6c31e, 62bfd74f, e200b506, 241d0481, e8a3e704, 138e596d, 71491728`.
- Tested: strict deterministic algorithms, TF32 off / matmul `highest`, `CUBLAS_WORKSPACE_CONFIG`, OMP/MKL=1, NCCL Ring/Simple, AdamW `foreach=False`, single 512 MB DDP bucket + `gradient_as_bucket_view`.
- Epoch 1 loss is bit-identical; first divergence is epoch 2 (`4.85e-12`); no deterministic-op error is raised. Embedding/matmul/NCCL/toy-DDP probes are bit-identical, so the residual is in the real trainer's multi-bucket DDP/optimizer path.
- Stage3 on the same SID: A `2,328`, B `2,289`, delta `39` hits (302 gained / 263 lost).
- Stage2 one run ≈100 s (~2× #653); Stage3 ≈330 s.
- **Recommendation: do not merge these switches as a determinism guarantee.** Gate B remains `2,237` from #653; the real-trainer DDP path needs a separate fix. Evidence `results/research/issue664/`; commit `d5cc11a23`.
