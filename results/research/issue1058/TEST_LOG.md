# Issue #1058 test and smoke log

## Recip pilot pytest

```text
pytest tests -q
69 passed, 1 warning in 8.04s
```

The v24-specific tests are `tests/test_v24_edgeweight_graphrecip.py` and
`tests/test_v24_zero_target_recip.py`; both passed.

## Single-card CUDA

```text
V24_CUDA_OK device=NVIDIA A100-SXM4-80GB loss=4.65176811
```

## CPU gloo DDP

Command:

```text
python -m torch.distributed.run --nproc_per_node=4 scripts/v24_smoke.py --ddp
```

Output:

```text
V24_DDP_OK world=4 loss=4.65176811
```

All ranks connected to 3 peer ranks; no non-finite or zero gradients.

## Target build

The pilot produced `branch=ON`, `kernel_active=true`,
`kernel_weight_all_one=false`, positive bounded edge weights, an edge
fingerprint, and a target digest different from the frozen Phase 1 digest.
Full values are in `TREE_MANIFEST.json`.
