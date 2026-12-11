# Issue #1054 gated v23 contract (frozen before implementation)

**Status:** frozen 2026-12-11. `INFRA_MODE = FROZEN`. No formal training.

## 1. Gated target

### `build_gated_target(...)`

| input | requirement |
|---|---|
| `frozen_path` | Phase 1 frozen target (or its bitwise Phase 3 `g=0` copy) |
| `graph` | motif graph on the Phase 1 lineage |
| `calibration` | `GK.load_calibration()` dict with `curvatures` and `gain` |
| `build_target` | the tree's `GK.build_target` |
| `target_cls` | `GraphTarget`, `WedgeTarget`, or `FFLTarget` |
| `on_target_path` | rank-local output path (not a frozen target) |
| `gain` | `calibration["gain"]` |
| `mechanism_wired` | `True` (the trainer imports and calls the kernel build) |
| `graph_regime_probe_passed` | `load_probe_passed(RESULT_DIR/graph_regime_probe.json, ARM_NAME)` |

Output: `(target_object, identity)`.

### OFF

`gate.should_activate` is false. Return `target_cls(frozen_path)` and the
identity from `gate.identity(frozen_path)`. The frozen arrays and
`content_digest` are returned unchanged; no arithmetic, no `* 1.0`, no `+ 0.0`.

### ON

All gate checks pass. Call `build_target(graph, item_ids, calibration=..., gain=...)`.
Require:

- `gain > 0`;
- `kernel_active == True`;
- `kernel_weight_all_one == False`;
- `content_digest != frozen content_digest`.

Write the arrays to `on_target_path`, load `target_cls(on_target_path)`, and
record `branch="ON"`, the gate decision, the signals, the ON target SHA and the
frozen digest.

## 2. Gate formula

Same as #1053:

```
activate = mechanism_wired
           AND graph_regime_probe_passed
           AND finite
           AND ||c|| >= 1e-12
           AND gain >= 1e-12
           AND coverage >= 0.50
           AND condition_number <= 1.30
           AND effective_rank >= 30.0
```

Five byte-identical copies (`gate.py`, SHA-256
`330b79430b93ced0c8fdfadcb70b5f87abcc2677525b87548b8c1c6cb0f5e0a3`). No motif
name, table or per-motif constant.

## 3. Graph-regime probe receipt

`probe_harness.run_probe` writes `receipt.json`:

```json
{
  "schema": "genrec.issue1054.graph_regime_probe/1",
  "arm": "<ARM_NAME>",
  "epochs": 520,
  "ramp_start_epoch": 500,
  "formal": true,
  "passed": true,
  "runs_equal": true,
  "graph_loss_seen": true,
  "run_hashes": [{"losses": "...", "graph_losses": "...",
                  "sid_sha256": "...", "checkpoint_sha256": "..."}, ...]
}
```

`gated_target.load_probe_passed` accepts it only when `passed`, `formal`,
`arm` matches, `epochs >= 520`, `ramp_start_epoch == 500`, and
`graph_loss_seen` are all true. A micro receipt (`epochs=2`, `ramp=0`) is
rejected even if `passed=true`.

The harness compares ordered `losses`, ordered `graph_losses`, `sid_sha256` and
`checkpoint_sha256` (use `hash_checkpoint_tree` for a directory tree). A mismatch
sets `passed=false`.

## 4. Boundary conditions

| condition | behavior |
|---|---|
| missing/invalid probe receipt | OFF `graph_regime_probe_not_passed` |
| `mechanism_wired=False` | OFF `mechanism_not_wired` |
| frozen target missing | `FileNotFoundError` |
| ON build returns gain 0 | `ValueError` |
| ON digest equals frozen | `ValueError` |
| zero curvature / zero gain | OFF |
| rank-local ON path | each rank writes `on_target.rank{rank}.npz`; no shared-write race |

## 5. Verification plan

| check | evidence |
|---|---|
| 5 gate copies identical | `artifact_sha256.json` |
| 5 trainers use `GT.build_gated_target` and `GK.build_target` | `tests/test_wiring.py` |
| ON identity, OFF bitwise, 5 decisions | `wiring_probe.json`, `tests/test_wiring.py` |
| direct kernel build differs from frozen for all 5 | `wiring_probe.json` |
| micro probe reaches graph loss and rejects micro receipt | `tests/test_probe_harness.py` |
| model 20/20 | `model_zero_diff.json`, `tests/test_model_unchanged.py` |
| target SHA unchanged | `target_sha.json`, `tests/test_target_unchanged_off.py` |
| DDP/CUDA smoke | `smoke_gated.json`, `ddp_smoke_m3.log` |

## 6. Paper / official implementation

There is no paper counterpart for the gate or the probe harness; both are new
safety devices for the v23 line. The kernel formulas are unchanged from the
archived v23 modules. The only kernel-identity adjustment is the recip v23 ON
target's input hashes, changed from the forward lineage to the Phase 1 undirected
k64 lineage; the arrays are built from the undirected graph.
