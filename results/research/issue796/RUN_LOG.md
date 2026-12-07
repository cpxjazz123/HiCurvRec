# Issue #796 run log — v13 implementation only (no training)

| time (local) | step | outcome |
|---|---|---|
| 13:47–13:55 | diagnosis `diagnose.py` (v12 vs v13 vs v11 on graphm3; v13 vs v11 on graphwedge; spectra; Procrustes) | exit 0, 113 s; `DIAGNOSIS.json`/`.log` |
| 13:54 | diagnosis rerun with the v11 m3 kernel added | exit 0, 40 s |
| 13:55 | copy `graphcoord/TIGER_2018_graphm3_rq` file-by-file to `TIGER_2018_graphm3_geokernel_v13_rq`; add `curvdiff_m3.py`, `zero_diag.py`, stable SVD, kernel, trainer wiring | 15 files identical, 2 modified, 0 missing |
| 13:56 | red proof against the v12 kernel (`red_proof.py`) | exit 1 as intended: no `balanced_cap`, no `WEDGE_GAIN_REF`, unit `DECAY_CAP`, flat min |
| 13:56 | build target `graphm3_geokernel_v13_coords.npz`, identity, sidecar, v12 comparison | exit 0; sha256 `d9ae3212…`, digest `48e43734…`, 7,852 valid |
| 13:59 | pytest (tree full suite) | `59 passed in 104.37s` |
| 13:59 | DDP smoke, real `world_size=4` (gloo, CPU), project interpreter | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 14:00 | provenance (git SHA, copy manifest, mechanism diff, model zero diff, frozen inputs) | exit 0; `PROVENANCE.json` |
| 14:05 | commit + push, close issue | pending |

Commands (exact):

```
$PY results/research/issue796/diagnose.py
$PY results/research/issue796/build_target.py
$PY -m pytest tests -q                      # cwd = stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v13_rq
$PY -m torch.distributed.run --nproc_per_node=4 scripts/ddp_smoke.py
$PY results/research/issue796/provenance.py
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9` (torch 2.8.0+cu128).
No Stage2 training, SID export, admission, Stage3, Stage4 or R2 upload was started.
