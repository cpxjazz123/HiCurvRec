# Issue #564 run log — GeoQuantRQ

## Mode

`FROZEN`: the issue authorizes the candidate mechanism and its dedicated tests.
The candidate is a file copy of
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` plus the #562
`curvquant.py`/`curvdiff.py` operators; infrastructure is untouched.

## Inputs

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be...b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05...5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664...15712d` |
| `results/research/issue564/motif_wedge_geoquant_coords.npz` | `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57` |

The calibration target is the deterministic #550 `curvdiff` output:
`c* = [-0.31871453, 0.62221783, 0.66094804, 0.64508620]`,
block scales `[0.82127327, 0.99569947, 0.9963384, 0.99608594]`,
audit log distortion `0.0048351204`, Spearman `0.95586866`.

## Implementation checks

- `TIGER_2018_graphwedge_geoquant_rq` has no learnable `rq.alpha`; `curvquant`
  constants are frozen.
- `curvature_scale(0)=0`, `(50)=0.5`, `(>=100)=1`.
- KMeans initialization runs at exact zero curvature.
- Tests and four-rank gloo smoke recorded below.

## Tests

- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphwedge_geoquant_rq/tests -q`
  -> `44 passed`.
- Four-rank gloo smoke: `DDP_OK world=4 loss=0.23901902 coord=0.01744233
  curvature_scale=1.0 token_consistent=True`.
- Warmup: epoch `0 -> 0`, `50 -> 0.5 c*`, `>=100 -> c*`.
- Calibrated curvature is not a parameter; `gradcheck` on the curvdiff geometry
  passed with `atol=1e-4, rtol=1e-3`.

## Stage2

- run id: `stage2_9ffbd05743ff44deaf56e17d02a08f47`
- worker pid: `583045`
- four cards, `world_size=4`, 1024 rows/rank, global 4096, 1000 epochs, seed 42.

Smoke pending at dispatch; the formal run starts only after the real one-epoch
entry check passes.

## Gate

Pending.

## Stage3 / Stage4

Not started; gated by the SID gate.
