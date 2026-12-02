# Issue #488 run log

## Mode

`FROZEN`: the issue authorises a candidate mechanism and its dedicated tests, not
public infrastructure.  The candidate is a file-for-file copy of
`stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`; only the target geometry is
replaced.

## Inputs verified

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be…b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05…5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664…15712d` |

## Target

`results/research/issue488/motif_tri_coords.npz`
sha256 `25cc820cd78e42cf8bedb408d5f6ffae6a440909a0653927a18f1c93e19c5ca1`,
content digest `48869ef82849b37341c96fd47986e1d35286300da4e7b37b012cbec5f3c6aae3`.
Motif histogram: 73,447 motif edges, 204,756 triangles; valid 7,852, masked
2,070 (9 isolated + 31 degree-one + 2,030 triangle-free), coverage 0.791373.

## Provenance

`PROVENANCE.json` records baseline commit `8fb2a90a`, every baseline/candidate
file hash, and the diff: changed `graphcoord.py` (declared target identity only)
and `train_rqvae.py` (arm name, repo marker, target path/hash, result-dir logs);
added `graphm3.py` and `tests/test_graphm3.py`.

## Next

Run the dedicated tests and the four-rank smoke, then the frozen four-rank
Stage2, the layer record, the SID gate, Stage3, Stage4, analysis and R2.
