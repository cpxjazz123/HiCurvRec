# Issue #805 run log — graphrecip v15 implementation only (no training)

| time (local) | step | outcome |
|---|---|---|
| 15:42 | copy `graphcoord/TIGER_2018_graphrecip_rq` file-by-file → `TIGER_2018_graphrecip_geokernel_v15_rq`; add `curvdiff_mixed.py`, `zero_diag.py`, stable SVD, v15 kernel, trainer wiring | 14 files identical, 2 modified, 0 missing |
| 15:50 | red proof against the v14 recip kernel | exit 1 as intended: no signed gate/effective local weight, unsigned block weights, lw fixed at 0.2 |
| 15:58 | `diagnose.py` (four motifs, one formula; kernel stats, ordering correlations, Procrustes) | exit 0; `DIAGNOSIS.md/.json/.log` |
| 16:04 | `build_target.py` (target, identity, sidecar, v14/v9 comparisons) | exit 0; sha256 `cb0b1963…`, digest `bf098055…`, 2,052 valid |
| 16:05 | `provenance.py` (git SHA, manifest, mechanism diff, model zero diff, frozen inputs) | exit 0; `PROVENANCE.json` |
| 16:06 | pytest (tree full suite) | `59 passed in 79.26s` |
| 16:07 | DDP smoke, real `world_size=4` (gloo, CPU) | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 16:12 | spectrum correction: weight the adjacency before the SVD in `diagnose.py` | effective rank `31.9472` (weighted) |
| 16:16 | commit + push, close issue | pending |

Commands:

```
$PY results/research/issue805/diagnose.py
$PY results/research/issue805/build_target.py
$PY -m pytest tests -q                    # cwd = stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v15_rq
$PY -m torch.distributed.run --nproc_per_node=4 scripts/ddp_smoke.py
$PY results/research/issue805/provenance.py
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9` (torch 2.8.0+cu128).
No Stage2 training, SID export, admission, Stage3, Stage4 or R2 upload was started.
