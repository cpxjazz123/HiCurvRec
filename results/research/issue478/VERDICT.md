# Issue #478 verdict

## Acceptance table

| Requirement | Actual | Evidence | Verdict |
|---|---|---|---|
| Deterministic fallback for zero-edge eligible codes | 8 codes use `structureless_kmeans`, 2-means n_init=10 seed42, density 0 | `init_evidence.json`; fallback test | PASS |
| A same-size code with internal edges stays on graph branch | graph/Fiedler branch retained | `test_same_size_code_with_internal_edges_stays_on_graph_branch` | PASS |
| Coverage sum | eligible 25; fiedler 17; structureless 8; skipped 0; members 948/668/280/0 | `init_evidence.json` | PASS |
| Merge policy unchanged | 25 structural merges, no distance selection | selector test; `init_evidence.json` | PASS |
| 256 centers, no duplicates | split-only 281; merge-only 231; both 256; duplicate pairs 0; min distance `0.0052841487467273325` | `init_evidence.json` | PASS |
| Fallback determinism | two runs equal | fallback test | PASS |
| L1 initialization unchanged | L1 equality test; L1 SHA recorded | `test_l1_initialization_is_untouched_by_l2_candidate`; evidence | PASS |
| L3 initialization path unchanged | baseline L3 initializer after modified L2 residual; code path unchanged | `train_rqvae.py`, L3 SHA recorded | PASS (path; values follow L2) |
| Zero path | baseline KMeans centers bitwise | zero-path test | PASS |
| Loss/quant/coordinate/gradient | equal; loss `0.060221944004297256`; grad norm sum `0.3151230323148251` | `loss_invariance.json` | PASS |
| Four-rank DDP smoke | `DDP_OK world=4 loss=0.03797792` | `ddp_smoke.txt` | PASS |
| Future ER/margins/zero-hit/parent-span | contract documented; not executed | `CONTRACT.md` | PASS (documented; no training) |

Tests: `39 passed` in `pytest.txt`.

## Source binding

| Path | SHA-256 |
|---|---|
| `stage2_RQ-VAE/TIGER_2018_graphcut2_rq/graphcut2.py` | `b2684c69aa34bf1122ee85ec9bfe10d0a20953b38456677310723ab459079e4c` |
| `.../model/layers.py` | `1510ef521cdb8cf527ba15083547bf3eeb131d5aec598e6103c417140f303c5a` |
| `.../model/model.py` | `f2407e9a7ed7df0f6f20b6485b08b1efafecd85d82a40d16789273709128747d` |
| `.../train_rqvae.py` | `f634ca542bb33b5ccb174d97404858bb75d14c390302629d28faba6e3c738f67` |
| `.../tests/test_graphcut2.py` | `2b690be240e91b3ed251ae75483e7368c8e0fc883a7bc5979439c945ce31eb66` |
| `.../scripts/init_evidence.py` | `7c5995bbed94fe54fdb4d596aa1b5bf0bd32dd856263ced78d773284d9b3094e` |
| `.../scripts/loss_invariance.py` | `03bcb040543c90fb270cfbee40e469c0ed0e2250df8408970bd1d11fd6fab4eb` |
| `.../scripts/ddp_smoke.py` | `b7c5ec5f2a77d400d6395ee6cf132316b7eeece8c9779a2decab9ab3b05a3190` |

`MODULE_CHECKS.json` repeats commands, exit codes and logs.

## Root-cause / knowledge

- The eight previously skipped codes are the highest-hetero eligible group
  (0.921–1.000); they now use member-residual 2-means and contribute 280
  members to the covered set.
- Coverage is complete: 25 eligible = 17 graph + 8 structureless + 0 skipped.
- Structural merges remain graph-density based; 25 merges restore 256 unique
  centers.
- L1 weights are bitwise unchanged; L2 is the only modified initial level and
  L3 follows the baseline initializer on the resulting residual.
- H478-5 remains `UNTESTED`: no L2 zero-hit/ER/margin claim without training.

## Close check (Skill §6.4)

1. Production code implemented: **yes**.
2. Required tests actually executed: **yes**, `39 passed`.
3. Required training completed: **not applicable**; code-acceptance only.
4. Infra boundary: **yes**, `FROZEN`; candidate and Issue evidence only.
5. Any executable unfinished task: **no** within authorized scope.

The candidate remains queued; no Stage2/Stage3 run is claimed.
