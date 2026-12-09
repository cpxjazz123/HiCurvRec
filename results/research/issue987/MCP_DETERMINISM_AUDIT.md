# Issue #987 MCP_DETERMINISM_AUDIT

Updated after wiring. Status: **fixed** / **inherent** / **accepted** / **pending**.

## Stage2

| Entry point | Random source | Status | Location |
|---|---|---|---|
| MCP server startup | cuBLAS workspace unset | fixed: `GENREC_DETERMINISTIC=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=42`, single-thread BLAS, `PYTHONPATH=tools/research/determinism` | `tools/genrec-mcp/server.py` module-level block after `PY2` |
| `stage2_child_env` | env stripped/overwritten | fixed: `logical_env` copies `os.environ`; the block is inherited by worker, torchrun and trainer | `server.py::logical_env` / `stage2_child_env` |
| tree `set_seed` | re-enables `warn_only=True` and TF32 `"high"` | fixed: `sitecustomize.py` wraps `torch.use_deterministic_algorithms` and `torch.set_float32_matmul_precision` to force strict/highest | `tools/research/determinism/sitecustomize.py` |
| `model/layers.KMeans` | sklearn KMeans unseeded | fixed: global `sklearn.cluster.KMeans` factory `random_state=seed, n_init=1, lloyd`; `fit` under `threadpool_limits(1)` | same |
| DataLoader | shuffle without generator | fixed: generator seeded `42` injected when `generator is None` | same |
| worker in-process runpy | torch already imported in worker | fixed for the diagnostic path: `stage2_determinism_phase_a` runs `run_det.py` in a fresh subprocess; formal training runs through the launcher's fresh torchrun child. Accepted: the worker itself imports no trainer. | `server.py::tool_stage2_determinism_phase_a`, `launcher.py` |
| unsupported entry (non-Python) | cannot be wrapped | accepted/fail-closed: tree resolution + entry checks; probe refuses non-resolvable trees | `resolve_stage2_tree` |

## Stage3 (code only; no rerun)

| Entry point | Random source | Status | Location |
|---|---|---|---|
| `_stage3_parent` env | `FAST=True` default, no deterministic flag | fixed: harness sets `GENREC_DETERMINISTIC=1`, seed, CUBLAS, single-thread BLAS unless `GENREC_ALLOW_NONDETERMINISTIC=1` | `server.py::_stage3_parent` |
| warm daemon fork | env snapshot | fixed: daemon inherits the parent env built after the deterministic block | `_ensure_warm_daemon` |
| status | no deterministic/FAST/compile report | fixed: `launch.deterministic`, `launch.fast`, `launch.compile`, plus top-level `deterministic`/`nondeterministic_opt_out` | `tool_stage3_status`, `dispatch_tool` |
| trainer `FAST`/compile/dropout/beam | mode switch | accepted: #975 already validates the deterministic trainer path; no Stage3 run in this issue | `train_HG-Rec.py` |

## Verification boundary

- Stage2: two fresh 10-epoch runs per tree, compared on `first_batch_sha`, `init_sha`, `epoch_loss_sha`, `sid_sha` (Phase A).
- Stage3: unit/dry-run only; behaviour evidence is #975's three identical runs. No Stage3 training, no Stage4/R2.
- `model/*.py` zero-diff SHA-256 evidence in `PHASE_A_EVIDENCE.json`.
