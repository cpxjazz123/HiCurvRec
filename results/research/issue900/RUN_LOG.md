# Issue #900 RUN_LOG — K_geo v28 mechanism implementation (phase 1, no training)

Issue body sha256 `a0a77088d2023f9d411adcbc3bf980727a99e72fa7527ebd60c9e54dafe988c7`.
INFRA_MODE=FROZEN; training FORBIDDEN in phase 1.
Source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` (explicitly not v27/archive/closed candidates).

## Plan

1. Freeze checklist; copy source tree; verify model zero diff.
2. Implement v28 kernel (non-negative |c| local weights; cap_pos 2.0 + 0.5·tanh(aniso); same median-neutral saturation), geometry and zero-diag modules; wire trainer.
3. Mechanism tests + full tree pytest; real world_size=4 DDP smoke.
4. Copy manifest / mechanism diff / frozen inputs; evidence; commit+push; close.

## Log

- 2026-12-08: frozen CONTRACT; body sha256 recorded.

## Results (2026-12-08)

- Copied 16 files from `graphcoord/TIGER_2018_graphwedge_rq`; 15 byte-identical, only `train_rqvae.py`
  rewired; 6 added files; `model/*.py` 4/4 zero diff.
- Mechanism tests: **13 passed**; full tree: **49 passed / 0 failed / 0 skipped**.
- DDP gloo world_size=4: `DDP_OK world=4 loss=1.63077152 coord=0.00829349` (exit 0).
- Zero curvature/gain: `K===1` and bitwise-equal to `graphwedge.build_arrays`.
- Copy manifest / mechanism diff / frozen input shas / tree sha256sums written.
- No training, no SID export, no Stage3/4; no result directory created.
