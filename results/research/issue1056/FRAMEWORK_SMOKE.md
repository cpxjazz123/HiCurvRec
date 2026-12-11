# Issue #1056 framework smoke (2026-12-11)

**HEAD:** `b90ceebbef`
**Mode:** local sparse checkout, no GPU, no formal Stage2/Stage3.
**Verdict:** **NOT PASS** — MCP surfaces work, but Stage2 admission still has a
runtime blocker (`tools.stage2_runtime.anticollapse` missing).

## Test matrix

| check | result | evidence |
|---|---|---|
| `tools/stage2/server.py` import | PASS | exposes `stage2_start/status/stop/determinism_phase_a` |
| `tools/stage3/server.py` import | PASS | exposes `stage3_start/status` |
| tool schemas/args | PASS | `source_dir`/`tree`/`item_sids` as expected |
| `stage2_start` invalid tree | PASS | `started:false`, `refused`, `available_trees` |
| `stage2_status` synthetic tree | PASS | `status: idle`, no process spawned |
| `stage2_stop` idle tree | PASS | `stopped:false`, no process killed |
| `stage3_status` missing SID | PASS | `status: unknown`, `refused` |
| `stage3_status` synthetic SID | PASS | `status: idle`, no process spawned |
| Stage2/Stage3 unit tests | **FAIL** | 46 passed, 6 failed, 21 subtests passed |

## Unit test failures

Command:

```text
pytest tools/stage2_runtime/tests/test_determinism_gate.py \
       tools/stage2_runtime/tests/test_stage2_machine_admission.py \
       tools/stage2_runtime/test_entry_receipt.py \
       tools/stage2_runtime/test_execution_closure.py \
       tools/stage2_runtime/test_run_workspace.py \
       tools/stage2_runtime/test_training_admission.py -q
```

### P0 — runtime blocker: `anticollapse` package missing

`tools/stage2_runtime/anticollapse/` does not exist, but it is still imported:

- `tools/stage2_runtime/checks.py::check_entry` → `from .anticollapse import audit_sid`
  (after the one-epoch smoke; an ImportError here fails admission);
- `tools/stage2_runtime/checks.py::check_assignment_floor` → `.anticollapse`;
- `tools/stage2_runtime/baseline.py` → `stage2.anticollapse`;
- `tools/stage2_runtime/test_training_admission.py` patches
  `tools.stage2_runtime.anticollapse.patch_tree.apply_floor`.

The package existed before the MCP refactor under
`tools/research/stage2/anticollapse/`; it was not moved to
`tools/stage2_runtime/`.

Failing test:

```text
test_training_admission.py::AdmissionTests::test_machine_gate_and_worker_cannot_bypass_missing_credential
AttributeError: module 'tools.stage2_runtime' has no attribute 'anticollapse'
```

### P1 — stale Stage2 workspace tests after the runtime split

`test_run_workspace.py` loads only `tools/stage2_runtime/service.py` but expects
`derive_stage3_variant`, which now lives in
`tools/stage3_runtime/service.py`. It also uses a fake `Popen` without `poll`,
while the worker now polls the child. These are test-suite drift, not necessarily
runtime failures:

- `test_nested_sid_keeps_arm_identity_and_rejects_crossed_generation`
- `test_stage3_evidence_is_selected_by_exact_sid_not_newest_arm_file`
- `test_stage3_export_cannot_cross_source_or_checkpoint_generations`
- `test_worker_admits_then_runs_frozen_adapter_without_deleted_bootstrap`

### P2 — environment-only

`test_determinism_gate.py::test_stage3_gate_passes_on_identical_and_fails_on_diverged`
cannot run because the fixed interpreter path
`/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10` is absent in this
environment.

## Verdict

- MCP tool exposure and read-only/fail-closed paths: **PASS**.
- Stage2 real admission: **BLOCKED** by the missing `anticollapse` package.
- Do **not** start a formal Stage2/Stage3 run until the package is restored and
  the stale Stage2 workspace tests are updated.
- No model, frozen target or formal training was touched.
