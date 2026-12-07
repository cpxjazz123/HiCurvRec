# Issue #799 run log — graphrecip v13 implementation only (no training)

| time (local) | step | outcome |
|---|---|---|
| 14:33 | copy `graphcoord/TIGER_2018_graphrecip_rq` file-by-file → `TIGER_2018_graphrecip_geokernel_v13_rq`; add `curvdiff_mixed.py`, `zero_diag.py`, stable SVD, kernel, trainer wiring | 14 files identical, 2 modified, 0 missing |
| 14:34 | red proof against the v9 recip kernel | exit 1 as intended: no `balanced_cap`/`WEDGE_GAIN_REF`/robust scale, still tanh |
| 14:35 | `diagnose.py` (v13 vs v9 fields, spectra, Procrustes) | exit 0; `DIAGNOSIS.json/.log` |
| 14:39 | `build_target.py` (target, identity, sidecar, v9 comparison) | exit 0; sha256 `0cdccbb0…`, digest `1147c0ff…`, 2,052 valid |
| 14:41 | pytest (tree full suite) | `56 passed in 7.40s` |
| 14:42 | DDP smoke, real `world_size=4` (gloo, CPU) | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 14:40 | `provenance.py` (git SHA, copy manifest, mechanism diff, model zero diff, frozen inputs) | exit 0; `PROVENANCE.json` |
| 14:46 | commit + push, close issue | pending |

Commands:

```
$PY results/research/issue799/diagnose.py
$PY results/research/issue799/build_target.py
$PY -m pytest tests -q                    # cwd = stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v13_rq
$PY -m torch.distributed.run --nproc_per_node=4 scripts/ddp_smoke.py
$PY results/research/issue799/provenance.py
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9` (torch 2.8.0+cu128).
No Stage2 training, SID export, admission, Stage3, Stage4 or R2 upload was started.
