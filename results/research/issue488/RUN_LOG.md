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

## Stage2 formal run

- run `stage2_f0f28598ff2844e39eb9852b063419a3`, four ranks, 1024/rank, global 4096,
  1000 epochs, seed 42; wall `51.6 s`; final in-memory collision `0.071357`,
  occupancy `239/256/256` (max buckets `210/286/110`).
- SID sha256 `30acf8636ab60810567b96b0b2efa9e66b582fc3ff0e5c69bfc9997c85a804f2`;
  exported collision `0.071256`; `l1_hard_er=13.4357`; `audit_loss=0.045208`,
  `audit_swap_delta=6.3080e-05`; target coverage `0.791373`.
- SID gate: `allow=true` (collision `0.0713`, quant `0.0590`, rank `4.04`).

## Stage3 and closure

- generation `Dec-02-2026_19-35-59`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07924269336347489`, `R@10=0.09962861295010496` (2,468 hits).
- paired: vs `base_rq` **+375 (+1.514 pp)**, vs R2 163 `-82 (-0.331 pp)`,
  vs R2 123 `-98 (-0.396 pp)`; first failures `12271/8104/1161/768`;
  conditional `L2|L1=0.3517`, `L3|L2=0.7360`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS
  (`replay.log`); R2 six-piece `r2:genrec/197/` (`r2_upload.log`).
- Outcome: H10/H11 SUPPORTED, H19/H12 REFUTED; see `VERDICT.md`.
