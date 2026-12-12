# Issue #1101 fix report - v40 L1 capacity guard wiring

All fixes are in the existing v40 tree/evidence; no model or target change.

## D1 - guard must receive L1 capacity 512

The generic `l1_guard_capacity.classify` still defaults to `K=256` for callers
that omit the field, but v40 metrics now carry `l1_codebook_size=512`.  The new
test `test_v40_l1_capacity_512_is_honoured_from_payload` passes
`l1_unique=500`, `l1_collision=0.95`, `l1_codebook_size=512` and checks
`k=512`, no exception, and the correct normalized value.  A missing field with
`unique=300` remains fail-closed, as required.

## D2 - Stage2 SID payload fields

`results/research/issue1101/stage2_layers.py::build_record` now writes top-level:

- `l1_codebook_size` (512 for v40)
- `l1_collision`
- `l1_unique`

and still writes `l1_distinct`, L2/L3 prefixes, L3 collision and occupancy.
`test_stage2_layers.py` feeds a 500-unique synthetic SID table through the
payload builder and `l1_guard_capacity.classify`, checking `k=512` and OK.

## Verification

- candidate + evidence tests: **72 passed**
- 4-rank gloo DDP: `DDP_OK world=4`
- `model/*.py` 4/4; target/calibration/graph unchanged
- no Stage2/SID/Stage3/Stage4/R2
