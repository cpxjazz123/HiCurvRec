# Issue #565 run log — CurvKernelRQ

## Mode

`FROZEN`: the issue authorizes the candidate mechanism and dedicated tests.
The candidate is a copy of `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`;
the model, `graphcoord.py`, `graphcoord_reference.py`, and `graphwedge.py` stay
byte-identical.

## Inputs

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be...b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05...5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664...15712d` |
| `results/research/issue565/motif_wedge_curvdiff_coords.npz` | `287502766f...648d57` |
| `results/research/issue565/curvkernel_coords.npz` | `ce26878323f66f654d2652377501523321895d932c291f7a6fa831262e9f6058` |

Calibration: `c* = [-0.31871453, 0.62221783, 0.66094804, 0.64508620]`,
`tau = 0.66094804`, `sigma = 5.23776961`; kernel weights `min 0.22303728`,
`max 0.98026522`, `mean 0.64838658` over 230,728 motif edges; 9,913 valid nodes.

## Implementation checks

- Zero-curvature kernel weights are exactly one.
- Zero-curvature adjacency reproduces #501 target rows exactly.
- Target identity binds the target SHA256 and calibration SHA256.
- `graphcoord.py` / `graphwedge.py` / `model/` byte-identical to #501.
- Full suite: 43 passed.
- Four-rank gloo smoke: `DDP_OK world=4 loss=1.63077152 coord=0.00829349 token_consistent=True`.
- `PROVENANCE.json`: baseline commit `6134a9883`; target/calibration hashes bound.

## Stage2

Pending.

## Gate

Pending.

## Stage3 / Stage4 / R2

Not started; gated by the SID gate.
