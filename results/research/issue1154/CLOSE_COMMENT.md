Issue #1154 completed implementation-only (no training).

- Added `v60_export.py`: frozen Phase-1 L1 through `W.forward_v60`, fail-fast `assert_frozen_l1`, and `STAGE2_MANIFEST.json/.sha256` with `stage2_changed=0`.
- `tools/stage2_identity/export_check.py` now selects the tree adapter when present, asserts L1 before/after rewrite, validates the manifest, and preserves source hashes on a L2/L3 rewrite. This is the only public BUILD change (authorized by the issue’s “修复 Stage 2 导出路径” sentence).
- Trainer export now calls `VX.assert_frozen_l1(sid)` and `VX.write_manifest(...)`; single-card training is `micro_batch=1024`, `grad_accum=4`, global 4096.
- Half-split analyzer added; v60e is `ATTRIBUTION_UNDERPOWERED` because COUNT_ONLY has no per-user predictions.
- Real v60e checkpoint probe: adapter `same_l1=1.0`, `differing_items=0`, no rewrite. Generic `get_indices` path: 1,057/9,922 L1 mismatches and raises.
- Tests: 26 candidate passed; 7 v60f passed; 13 Stage2 identity passed. Offline precheck PASS (`l1_equal=true`, non-absorbable 0.808780).
- Tests: 25 candidate passed; 7 v60f passed; 13 Stage2 identity passed. Offline precheck PASS (`l1_equal=true`, non-absorbable 0.808780).
- No Stage2/SID/Stage3/Stage4/R2 training was run; frozen Delta `f1ea4cc2...`, model 4/4, collapse and direction gates preserved.
- Evidence: `results/research/issue1154/`; commit/push follows.
