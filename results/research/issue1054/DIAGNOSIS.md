# Issue #1054 diagnosis and implementation contract

This issue is the implementation follow-up to #1053. The root cause is inherited
and re-verified against the five Phase 3 trees.

## Inherited root cause (#1053)

1. **Kernel not active.** Phase 3 candidates loaded the frozen `g=0` target and
   never used a kernel target. Identity: `gain=0`, `kernel_active=false`,
   `kernel_weight_all_one=true`.
2. **Graph-regime gate coverage.** The 10-epoch probe is bitwise equal but stops
   before `RAMP_START_EPOCH=500`; final L1 partitions differed (ARI 0.26–0.51)
   and repeated Phase 1 runs spanned 125–301 hits.

## New finding in this issue

The Phase 3 recip trainer imported `geokernel_v36_recip`, the k=64 **Euclidean
baseline** whose `_load_gain()` is forced to `0.0`. Even a correct `build_target`
call would have returned the Euclidean target. Additionally, the v23 recip
`build_target(gain>0)` recorded forward-graph identity hashes, while the Phase 1
k64 base target uses the undirected graph lineage; the `GraphTarget` loader
rejected that identity.

Fix:

- import `geokernel_v23_recip` in the recip Phase 3 trainer;
- pass the undirected graph (`graphcoord.load_adjacency`), matching the Phase 1
  k64 base lineage;
- record the Phase 1 undirected identity hashes (`GC.GRAPH_SHA256`,
  `GC.ITEMS_SHA256`, `GC.TRAIN_SHA256`, `GC.METADATA_SHA256`) in the v23 recip
  ON target.

## Implementation shape

```
mechanism_wired = True
graph_regime_probe_passed = load_probe_passed(
    RESULT_DIR / "graph_regime_probe.json", ARM_NAME
)
calibration = GK.load_calibration()
target, gate_identity = build_gated_target(
    frozen_path=..., graph=..., calibration=...,
    build_target=GK.build_target, target_cls=...,
    on_target_path=RESULT_DIR / f"on_target.rank{rank}.npz",
    gain=calibration["gain"],
    mechanism_wired=True,
    graph_regime_probe_passed=...,
)
```

- OFF: return `target_cls(frozen_path)` and the frozen arrays; no arithmetic.
- ON: call `GK.build_target(gain>0)`, require `kernel_active`, `gain>0`,
  `kernel_weight_all_one=false`, and a digest different from Phase 1; write the
  ON target to a rank-local path and load it.

## Six pre-training questions (implementation, no formal training)

1. **Specific problem?** Phase 3 could not activate the kernel, and recip used
   the wrong kernel module; the comparison was a no-op.
2. **Evidence?** #1053 wiring audit; this issue's source audit and
   `wiring_probe.json`.
3. **Why does the change act on the cause?** The trainer now calls
   `GK.build_target(gain>0)` through the gate; the ON identity is checked for
   `gain>0`, `kernel_active`, and a digest different from Phase 1.
4. **Difference from prior?** A real kernel call, not a dead import; recip uses
   v23 rather than the v36 Euclidean baseline; OFF is bitwise.
5. **Metric?** ON/OFF identity checks, the five decisions, OFF bitwise, 20/20
   model files, micro probe self-test; no formal run.
6. **If it fails?** The next segment must fix the failing wiring/probe before any
   formal run; no test-hit tuning, no motif switch.

## Pre-registered decisions (unchanged from #1053)

| motif | decision | reason |
|---|---|---|
| m3 | ON | `well_conditioned` |
| ffl | ON | `well_conditioned` |
| wedge | OFF | `condition_number_above_max` |
| m4 | OFF | `condition_number_above_max` |
| recip | OFF | `coverage_below_min` |

These are re-checked in `wiring_probe.json` with a formal-shaped fixture receipt.
The fixture is labeled `fixture: true`; the production trainer reads
`RESULT_DIR/graph_regime_probe.json`, which is absent until the next segment runs
the formal 2×≥520 probe, so production remains OFF.
