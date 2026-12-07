# Issue #808 run log — graphrecip v16 implementation only (no training)

| time (local) | step | outcome |
|---|---|---|
| 16:31 | copy `graphcoord/TIGER_2018_graphrecip_rq` file-by-file → `TIGER_2018_graphrecip_geokernel_v16_rq`; add `curvdiff_mixed.py`, `zero_diag.py`, stable SVD, v16 kernel, trainer wiring | 14 files identical, 2 modified, 0 missing |
| 16:36 | red proof against the v15 recip kernel | exit 1 as intended: no gated s_abs, no tanh amplitude, abs fixed at 2 |
| 16:38 | `diagnose.py` first run | syntax error in the amplitude docstring; fixed and rerun |
| 16:44 | `diagnose.py` (four motifs, one formula; kernel stats, Pearson/Spearman, Procrustes) | exit 0; `DIAGNOSIS.md/.json/.log` |
| 16:45 | `build_target.py` (target, identity, sidecar, v15/v9 comparisons) | exit 0; sha256 `b70ebfa1…`, digest `9b7ceede…`, 2,052 valid |
| 16:47 | `provenance.py` (git SHA, manifest, mechanism diff, model zero diff, frozen inputs) | exit 0; `PROVENANCE.json` |
| 16:48 | pytest (tree full suite; one closed-form tolerance fixed to use the blended distance scale) | `58 passed in 7.29s` |
| 16:48 | DDP smoke, real `world_size=4` (gloo, CPU) | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 16:55 | commit + push, close issue | pending |

Commands:

```
$PY results/research/issue808/diagnose.py
$PY results/research/issue808/build_target.py
$PY -m pytest tests -q                    # cwd = stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq
$PY -m torch.distributed.run --nproc_per_node=4 scripts/ddp_smoke.py
$PY results/research/issue808/provenance.py
```

`PY = /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9` (torch 2.8.0+cu128).
No Stage2 training, SID export, admission, Stage3, Stage4 or R2 upload was started.
