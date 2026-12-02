# Issue #501 run log

## Mode

`FROZEN`: the issue authorizes a candidate mechanism and its dedicated tests, not
public infrastructure. The candidate is a file-for-file copy of
`stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`.

## Inputs verified

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be…b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05…5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664…15712d` |
| `assets/behavior_graph_2018/metadata.json` | `7b6ccc7f…c08fa2` |

## Target

`results/research/issue501/motif_wedge_coords.npz`
sha256 `2b11bac6204666ea1356b1cff62a7b728e239d2757cf521fd3c20bcda6d50c32`.
115,364 real undirected edges, all positive (share 1.0), mean weight 191.58,
max 1,212; valid 9,913 / masked 9 (the isolated nodes); coverage 99.91%.

## Tests and smoke

- Full suite `36 passed` (`tests.txt`), incl. `K_4 -> 0` (all masked), cube
  `Q_3` weight 4 on every edge, `K_2 -> 0`, closed triangle `-> 0`, real target
  hash/mask (`9,913 / 9`), zero weight, gradient, reload.
- Mutations: unit weights `3 failed`; dropping `-2 t_uv` `2 failed`
  (`MUTATIONS.md`).
- Four-rank gloo smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`
  (`ddp_smoke.txt`).
- `PROVENANCE.json`: baseline `6b54528d`, changed `graphcoord.py` (declared
  identity) + `train_rqvae.py`; added `graphwedge.py`, smoke, tests.
