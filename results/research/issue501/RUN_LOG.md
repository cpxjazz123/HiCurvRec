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

## Stage2 formal run

- run `stage2_d61a8a442ed145eda6d054d2cab4c3c3`, four ranks, 1024/rank, global
  4096, 1000 epochs, seed 42; occupancy `251/256/256`.
- SID sha256 `38e0f2c482448fb5e4645fe4354623380efe9c851e7a9bbaff4c128a4b109610`;
  exported collision `0.025801`.
- SID gate `allow=true` (collision `0.0258`, quant `0.1071` — above the 0.100
  diagnostic band with a warning, effective rank `7.81` below the 8.0 limit).
  Hard gate is collision < 0.40; the warning is recorded, not suppressed.

## Stage3 and closure

- generation `Dec-02-2026_22-41-45`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07912158889068303`, `R@10=0.09894235427095108` (2,451 hits).
- paired: vs `base_rq` **+358 (+1.445 pp)**, vs `graphm3` **−17 (−0.069 pp)**,
  vs `graphm4` +145, vs `graphffl` +147, vs `graphrecip` +319, vs R2 163
  −99, vs R2 123 −115; first failures `12807/7965/887/662`; conditional
  `L2|L1=0.3343`, `L3|L2=0.7782`; `l1_hard_er=16.382`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/208/` (46 files).
- Outcome: H36 REFUTED, H37 SUPPORTED, H38 REFUTED; see `VERDICT.md`.
