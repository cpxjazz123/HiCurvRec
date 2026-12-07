# Issue #802 run log — graphrecip v14 implementation only (no training)

| time (local) | step | outcome |
|---|---|---|
| 15:08 | copy `graphcoord/TIGER_2018_graphrecip_rq` file-by-file → `TIGER_2018_graphrecip_geokernel_v14_rq`; add `curvdiff_mixed.py`, `zero_diag.py`, stable SVD, v14 kernel, trainer wiring | 14 files identical, 2 modified, 0 missing |
| 15:12 | red proof against the v13 recip kernel | exit 1 as intended: no `rho*exp` weight, no median centring, saturated alpha |
| 15:22 | `diagnose.py` (four motifs, one formula: wedge/m3/m4/recip; kernel stats, spectra, Procrustes) | exit 0, 112 s; `DIAGNOSIS.md/.json/.log` |
| 15:24 | `build_target.py` (target, identity, sidecar, v13/v9 comparisons) | exit 0; sha256 `61032662…`, digest `3a2289a1…`, 2,052 valid |
| 15:26 | `provenance.py` (git SHA, manifest, mechanism diff, model zero diff, frozen inputs) | exit 0; `PROVENANCE.json` |
| 15:27 | pytest (tree full suite) | `57 passed in 8.03s` |
| 15:27 | DDP smoke, real `world_size=4` (gloo, CPU) | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 15:30 | commit + push, close issue | pending |

Commands:

```
$PY results/research/issue802/diagnose.py
$PY results/research/issue802/build_target.py
$PY -m pytest tests -q                    # cwd = stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v14_rq
$PY -m torch.distributed.run --nproc_per_node=4 scripts/ddp_smoke.py
$PY results/research/issue802/provenance.py
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9` (torch 2.8.0+cu128).
No Stage2 training, SID export, admission, Stage3, Stage4 or R2 upload was started.
