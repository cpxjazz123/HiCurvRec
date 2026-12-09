# Issue #987 MCP_DETERMINISM_REPORT

Scope is the revised issue: Stage2 code + only the 5-10 epoch reproduction gate;
Stage3 code/dry-run only, no Stage3 training, no 3x1000-epoch, no Stage4/R2.

## 1. Implementation

| Piece | File | What changed |
|---|---|---|
| deterministic defaults | `tools/genrec-mcp/server.py` | server sets `GENREC_DETERMINISTIC=1`, `DETERMINISM_SEED=42`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, single-thread BLAS, `PYTHONHASHSEED` and prepends `tools/research/determinism` to `PYTHONPATH`; `GENREC_ALLOW_NONDETERMINISTIC=1` is the only opt-out |
| process bootstrap | `tools/research/determinism/sitecustomize.py` | imported by Python before the trainer imports torch: seeds Python/NumPy/Torch, strict algorithms, cuDNN deterministic, TF32 off, matmul `highest`; wraps `use_deterministic_algorithms` / `set_float32_matmul_precision` so a tree's `set_seed` cannot relax them; KMeans factory (`random_state=seed, n_init=1, lloyd`, single-thread `fit`); fixed DataLoader generator |
| Phase A entry | `server.py::tool_stage2_determinism_phase_a` | MCP tool `stage2_determinism_phase_a`: two fresh `run_det.py` subprocesses, compares `first_batch_sha`, `init_sha`, `epoch_loss_sha`, `sid_sha`; refuses unresolvable trees |
| Stage2 env inheritance | `logical_env` / `stage2_child_env` | child env copies `os.environ`, so worker, torchrun and trainer all see the deterministic env |
| Stage3 harness | `server.py::_stage3_parent` | explicitly sets `GENREC_DETERMINISTIC=1` and the env above unless opted out; `env.update` does not override it |
| status | `dispatch_tool`, `tool_stage3_status` | `deterministic`, `nondeterministic_opt_out`, `bootstrap_version=issue987.v1`, `bootstrap_env_sha256`; Stage3 `launch` adds `deterministic`, `fast`, `compile` |
| output dirs | `run_det.py::prepare_out` | creates redirected `result/` and `logs/` (the two mechanism trees failed the first probe because the checkpoint save had no parent directory) |

`model/*.py` is untouched in every tree (hashes below).

## 2. Stage2 Phase A matrix (2 x 10 epoch, seed 42)

| Tree | model/*.py zero diff vs copy source | bitwise identical | compare | wall s (run1 / run2) |
|---|---|---|---|---|
| `TIGER_2018_base_rq_deterministic_calib_rq` | True | True | {'first_batch_sha': True, 'init_sha': True, 'epoch_loss_sha': True, 'sid_sha': True} | 57.651 / 7.333 |
| `TIGER_2018_graphm4_geokernel_v32_rq` | True | True | {'first_batch_sha': True, 'init_sha': True, 'epoch_loss_sha': True, 'sid_sha': True} | 7.946 / 7.239 |
| `TIGER_2018_graphffl_geokernel_v40_rq` | True | True | {'first_batch_sha': True, 'init_sha': True, 'epoch_loss_sha': True, 'sid_sha': True} | 7.163 / 7.719 |

Evidence: `PHASE_A_EVIDENCE.json` (per-file SHA-256 for each tree and its source,
plus both `run.json` blocks). Copy sources: base tree -> `baseline/TIGER_2018_base_rq/model`;
graphm4 v32 -> `graphcoord/TIGER_2018_graphm4_rq/model`; graphffl v40 ->
`graphcoord/TIGER_2018_graphffl_rq/model`. Only `__pycache__` differed.

Runs were started through the MCP tool and produced
`results/research/issue987/phase_a/<tree>/run{1,2}/run.json`.
The three trees include the pure-RQ calibration tree (#975 `base_rq`) and two
mechanism trees. The first probe of `base_rq` ran cold (57.651 s); warm 10-epoch
runs are 7.2-7.9 s per run - the bootstrap binds KMeans to one thread; the measured wall time is recorded here.

Fail-closed evidence: `TIGER_2018_base_rq` (not a resolvable MCP tree name) was
refused with the available-tree list; no silent fallback to non-deterministic
training. Baseline tree naming: MCP resolves the #975 calibration copy
`TIGER_2018_base_rq_deterministic_calib_rq`, which is pure TIGER base RQ.

## 3. Stage3 (no training)

- `stage3_start` harness env explicitly sets `GENREC_DETERMINISTIC=1`; the unit
  test asserts the assignment precedes `env.update` and that the update block
  does not contain the key.
- `stage3_status` on the finished base-RQ SID reports:
  top-level `deterministic: true`, `nondeterministic_opt_out: false`,
  `bootstrap_version: issue987.v1`; `launch = {deterministic: true, fast: false, compile: true}`.
- Behaviour evidence is #975's three full runs (1,744 hits x3, checkpoint
  `b5e6d415...` x3, span 0), cited from the issue. **No Stage3 run was started.**

## 4. Tests

- `tools/genrec-mcp/tests/test_deterministic_mcp.py`: **4 passed** - strict flags
  survive a tree `set_seed`, KMeans/DataLoader are seeded, dispatch reports
  deterministic + bootstrap metadata, harness env is explicit and not overwritten.
- `tools/research/determinism/tests`: **3 passed** - including the new
  `prepare_out` regression test for the missing checkpoint parent directory.
- Whole `tools/genrec-mcp/tests` was also run; 11 pre-existing failures remain
  (`test_stage3_collision_gate.py`, `test_stage3_layer_record.py`,
  `test_stage3_metric_identity.py` - missing `results/research/issue252/*`
  fixtures and gate fixtures). They are unrelated to this change and were not
  modified.

## 5. Boundaries honoured

- No 3x1000-epoch Stage2, no stage3_start, no Stage4/R2.
- No mechanism/hyperparameter/protocol/evaluation-set changes.
- Mechanism trees launched only through the MCP diagnostic tool; outputs live
  under `results/research/issue987/phase_a/`.
