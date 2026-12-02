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

## Stage3 and closure

- generation `Dec-02-2026_23-09-30`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07912158889068303`, `R@10=0.09797351848861618` (2,427 hits).
- paired: vs `base_rq` **+334 (+1.348 pp)**, vs `graphm3` **−41 (−0.166 pp)**,
  vs `graphwedge` −24, vs `graphm34` +101, vs `graphm4` +121, vs `graphffl`
  +123, vs `graphrecip` +295, vs R2 163 −123, vs R2 123 −139; first failures
  `11726/8558/1241/820`; conditional `L2|L1=0.3440`, `L3|L2=0.7235`;
  `l1_hard_er=21.273`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/210/` (46 files).
- Outcome: H39/H40/H41 all REFUTED — fixed equal-weight mixing is sub-additive.
