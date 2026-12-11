# Issue #1058 test and smoke log

## Active-tree pytest

Each command was run from its tree with `genrec_env_v2`:

```text
pytest tests -q
m3:    49 passed
m4:    46 passed
ffl:   44 passed
wedge: 44 passed
recip: 69 passed (one NumPy deprecation warning)
```

The v24-specific tests are `tests/test_v24_edgeweight_<motif>.py`,
`tests/test_v24_zero_target_<motif>.py`, and the existing tree suites.

## Single-card CUDA

```text
V24_CUDA_OK device=NVIDIA A100-SXM4-80GB loss=4.65176811
```

Run for graphm3, graphm4, graphffl, graphwedge, graphrecip.

## CPU gloo DDP

Command:

```text
python -m torch.distributed.run --nproc_per_node=4 scripts/v24_smoke.py --ddp
```

Output for each tree:

```text
V24_DDP_OK world=4 loss=4.65176811
```

All ranks connected to 3 peer ranks; no non-finite or zero gradients.

## Target builds

All five builds produced `branch=ON`, `kernel_active=true`,
`kernel_weight_all_one=false`, positive bounded kernels, edge fingerprints, and
target digests different from the frozen Phase 1 digests. Full values are in
`TREE_MANIFEST.json`.
