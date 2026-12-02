# Issue #476 verdict

## Acceptance table

| Requirement | Actual | Evidence | Verdict |
|---|---|---|---|
| Copy baseline file-by-file; record SHA/manifest/diff | 13 baseline files; baseline commit `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a`; hashes and diff recorded | `BASELINE.json`, `CANDIDATE_DIFF.patch` | PASS |
| `hetero_by_code` semantics | hand labels: 1/40, 1, 1/30; eligibility is size>=30 and hetero>=median | `test_hetero_and_eligibility_are_size_and_median_only` | PASS |
| Cross-parent regression | global L2 members `[0,1,2,3]` span L1 parents `{0,1}` | `test_global_l2_members_are_not_grouped_by_l1_parent` | PASS |
| L1 initialization untouched | L1 weights equal baseline after L1 init | `test_l1_initialization_is_untouched_by_l2_candidate` | PASS |
| K5+K5 bridge | 5/5, cross=1, ncut=2/21 | `test_k5_bridge_is_split_between_the_two_cliques` | PASS |
| Structural merge prefers cross-density | close/no-edge rejected, far/dense selected | `test_structural_selector_ignores_close_centers_without_edges` | PASS |
| Zero-overload path | baseline KMeans centers bitwise | `test_centers_zero_path_and_real_split_conservation` | PASS |
| Center count/uniqueness | real: 25 eligible, 17 splits, 8 no-edge unsplittable, split-only 273, merge-only 239, both 256, duplicate pairs 0, min distance `0.005284149350809771` | `init_evidence.json` | PASS |
| L2 receipt fields | `hetero_threshold=0.9148550724637681`, eligible/split details, merge `x`/sizes/ncut, three-level hashes | `init_evidence.json` | PASS |
| Loss/quantization/coordinate/gradient | equal; loss `0.060221944004297256`; grad norm sum `0.3151230323148251` | `loss_invariance.json` | PASS |
| Four-rank DDP smoke | `DDP_OK world=4 loss=0.03797792` | `ddp_smoke.txt` | PASS |
| No training/Stage2/Stage3/replay | none executed | `RUN_LOG.md` | PASS |
| Future ER/margins/zero-hit shares | contract documented; not executed | `CONTRACT.md` | PASS (documented; no training) |

Tests: `37 passed` in `pytest.txt`.

## Source binding

| Path | SHA-256 |
|---|---|
| `stage2_RQ-VAE/TIGER_2018_graphcut2_rq/graphcut2.py` | `10bb04c1c2824bd73293ef247c5508ca660cbdd1d6f8036f30ca1c903da97937` |
| `.../model/layers.py` | `1510ef521cdb8cf527ba15083547bf3eeb131d5aec598e6103c417140f303c5a` |
| `.../model/model.py` | `f2407e9a7ed7df0f6f20b6485b08b1efafecd85d82a40d16789273709128747d` |
| `.../train_rqvae.py` | `f634ca542bb33b5ccb174d97404858bb75d14c390302629d28faba6e3c738f67` |
| `.../tests/test_graphcut2.py` | `efdfd5e4a32ca18720b655745281019a875109fab45f54b986daa1c6dccddfde` |
| `.../scripts/init_evidence.py` | `8084107f37ed9ca85046138c83925bcf64936dcd96fe900d69e1ff8901ba44d6` |
| `.../scripts/loss_invariance.py` | `42532c38087424b38c35e221ff72e08bfadeb1c29eb2958158d5e82701db83f9` |
| `.../scripts/ddp_smoke.py` | `b7c5ec5f2a77d400d6395ee6cf132316b7eeece8c9779a2decab9ab3b05a3190` |

`MODULE_CHECKS.json` repeats commands, exit codes and logs.

## Root-cause / knowledge

- L2 codes are global: 181/183 cross L1 parents, so the split uses global
  membership; the regression test covers this.
- 25 L2 codes meet the hetero/size trigger; 17 have non-empty induced graphs
  and are split; 8 are no-edge unsplittable.
- 17 structural merges restore 256 unique centers; 11 component cuts and 6
  `fiedler_core` cuts are recorded.
- L1 remains baseline; loss, quantization, coordinate readout and gradients are
  equal for equivalent initialization.
- H476-6 remains `UNTESTED`: no L2 zero-hit/ER/Recall claim is made without
  training.

## Close check (Skill §6.4)

1. Production code implemented: **yes**.
2. Required tests actually executed: **yes**, `37 passed`.
3. Required training completed: **not applicable**; the Issue explicitly
   assigns code acceptance only.
4. Infra boundary: **yes**, `FROZEN`; only the candidate tree and Issue
   evidence changed; no baseline/assets/public-Infra edits.
5. Any executable unfinished task: **no** within the authorized scope.

The candidate remains queued; no Stage2/Stage3 run is claimed.
