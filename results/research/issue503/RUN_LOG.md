# Issue #503 run log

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

`results/research/issue503/motif_m3w_coords.npz`
sha256 `bb69d10b5304de01869148af98be7fb16637a1dbd06ff193c7d2a923039beba4`;
73,447 triangle edges + 115,364 open-wedge edges, union 115,364 = every real
undirected edge (share 1.0); valid 9,913 / masked 9; coverage 99.91%.

## Tests and smoke

- Full suite `37 passed` (`tests.txt`): `K_4` carried by `S_tri` alone, cube
  `Q_3` by `S_wedge` alone, dumbbell mixes both and differs from each single
  operator, `K_2` zero, real target hash/mask (`9,913 / 9`; 73,447 / 115,364 /
  115,364 edges), zero weight, gradient, reload.
- Mutations: triangle weight 0 `1 failed`; wedge weight 0 `1 failed`.
- Four-rank gloo smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`.
- `PROVENANCE.json`: changed `graphcoord.py` (declared identity) +
  `train_rqvae.py`; added `graphm3w.py`, smoke, tests.

## Stage2 formal run

- run `stage2_a36a19f8785b422bb2af670335b756c2`, four ranks, 1024/rank, global
  4096, 1000 epochs, seed 42; occupancy `248/256/256`.
- SID sha256 `29d7952f572ac945929c20e399cdb2373b7ec354f371665eb794743fb73dcfa5`;
  exported collision `0.044044`.
- SID gate `allow=true` (collision `0.0440`, quant `0.0793` in band, effective
  rank `7.27`; no warnings).
