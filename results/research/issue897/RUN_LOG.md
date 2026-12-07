# Issue #897 RUN_LOG — K_geo v27 mechanism implementation (phase 1, no training)

Issue body sha256 `71011b84aed5377a0cb737626aafbeeafa363d7ab59eeef0ba88eac0814da4ca`.
INFRA_MODE = FROZEN; training FORBIDDEN in phase 1. Source tree: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.

## Plan

1. Freeze checklist; record source tree file list and hashes.
2. Copy tree → `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq`; verify `model/*.py` byte-identical.
3. Implement `curvdiff_v27.py`, `zero_diag_v27.py`, `geokernel_v27_wedge.py`; wire `train_rqvae.py`.
4. Write mechanism tests (zero-curvature bitwise, all-positive/mixed sign, self-loops/symmetry, same-degree,
   gradcheck, zero-weight) and run the full tree pytest with python3.9.
5. Run real world_size=4 DDP smoke (gloo) with python3.9.
6. Build copy manifest / mechanism diff / frozen inputs; write evidence; commit+push; close.

## Log

- 2026-12-08: frozen CONTRACT; body sha256 recorded.

## Results (2026-12-08)

- Copied 16 files from `graphcoord/TIGER_2018_graphwedge_rq`; 15 byte-identical, only `train_rqvae.py`
  rewired; 6 added files; `model/*.py` 4/4 zero diff.
- Mechanism tests: **12 passed**; full tree: **48 passed / 0 failed / 0 skipped**.
- DDP gloo world_size=4: `DDP_OK world=4 loss=1.63077152 coord=0.00829349` (exit 0).
- Zero curvature/gain: `K===1` and bitwise-equal to `graphwedge.build_arrays`.
- Copy manifest / mechanism diff / frozen input shas / tree sha256sums written.
- No training, no SID export, no Stage3/4; no result directory created.
