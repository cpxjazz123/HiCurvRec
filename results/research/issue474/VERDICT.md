# Issue #474 verdict

## Acceptance table

| Requirement | Actual | Evidence | Verdict |
|---|---|---|---|
| Hetero trigger replaces size trigger | H=0.896551724137931; old size `[82,122,183]`; hetero `[13,32,77,95,99,106,116,126,186,187,201,221,237,241,243]`; intersection empty | `init_evidence.json`; `DIAGNOSIS.md` | PASS |
| Synthetic largest-homogeneous vs medium-heterogeneous case | old size trigger selects `[0]`; hetero trigger selects `[1]` | `test_hetero_trigger_prefers_the_heterogeneous_medium_code` | PASS |
| Structural merge replaces distance selection | close-center/no-edge pair rejected; far-center/dense-edge pair selected | `test_structural_selector_ignores_close_centers_without_edges` | PASS |
| Receipt records merge x, sizes, ncut change | 14 merged pairs each have `x`, `sizes`, `ncut_before=...`, `ncut_after=0`, `ncut_delta` | `init_evidence.json` | PASS |
| Split-only / merge-only / both controls | split-only 270; merge-only 242; both 256 | `init_evidence.json` | PASS |
| Center count 256 and no duplicates | 14 splits, 14 structural merges, 256 centers, duplicate pairs 0, min distance `0.0061892639809818595` | `init_evidence.json` | PASS |
| K5+K5 bridge retained | 5/5, cross=1, ncut=2/21 | `tests/test_known_answers.py` | PASS |
| Zero-overload path = baseline KMeans | no eligible code returns untouched baseline centers bitwise | `test_centers_are_deterministic_and_zero_path_matches_baseline_kmeans` | PASS |
| Loss/quantization/coordinate/gradient unchanged | all equal; loss `0.060221944004297256`; grad norm sum `0.3151230323148251` | `loss_invariance.json` | PASS |
| Four-rank DDP smoke | `DDP_OK world=4 loss=0.03797792` | `ddp_smoke.txt` | PASS |
| Deterministic repeated init | two process runs produced centers SHA `db45d38d...` and identical split/merge records | `init_evidence.json`, `tests/test_graphcut.py` | PASS |
| No training/Stage2/Stage3/replay | none executed | `RUN_LOG.md` | PASS |
| Future ER/margin/zero-hit reporting | contract documented; not executed | `CONTRACT.md` | PASS (documented; no training) |

Tests: `43 passed` in `pytest.txt`.

## Source binding

| Path | SHA-256 |
|---|---|
| `stage2_RQ-VAE/TIGER_2018_graphcut_rq/graphcut.py` | `1bd42132fbe45ab2aed02fc3f322658ce9c03dd5677b4f0002eba6bafe5c0824` |
| `.../graphcut_reference.py` | `72bbd81446344a292820951e138fffe2cd4e925f1f83591d1817276ea0d98774` |
| `.../model/layers.py` | `b074fee007e246e7ac6418a3d94dd73ac2d75528e8414fcc682258d8086800e3` |
| `.../model/model.py` | `8f571c86b4ea718ffb506bfca746f84fc2592ffec8c77c7c95d9f01a2113d133` |
| `.../train_rqvae.py` | `eb00b87607087a1798f1f385e1a2ebe4403429b7c64341cc88faa93f1a350fc4` |
| `.../tests/test_graphcut.py` | `590401d6096ca78e89486272091e8acfb8bdfffb0acfa63ae87a211ddf7c301e` |
| `.../tests/test_known_answers.py` | `8024add17035e52d7337373859caa55f2b6f6a5d42a114a1b42676e62cb6a82c` |
| `.../tests/test_reference.py` | `f302b11b4c556e7b955b0f34c524ec7eef78b16b760d7300cfd6189d8992d308` |
| `.../tests/test_mutation.py` | `3c6284db779475a6724fe98f6886000f69c34a53923a90ef5b941502cb0ef8fd` |
| `.../scripts/ddp_smoke.py` | `7ec597b733dea295692233a71785093b5fc9dd8b78472a6f3add9340cd477ee7` |
| `.../scripts/loss_invariance.py` | `3ff15f9cc58093161b39b94927df74e6bfdce3b7e1c817c14046f30d91f98276` |
| `.../scripts/init_evidence.py` | `4e814b5e8c2cf6eaf9ca4f093f8ff283b8caafc5e549a616d944bf63df0ce51f` |

`MODULE_CHECKS.json` repeats the paths, hashes, commands, exit codes and logs.

## Root-cause / knowledge

- The old trigger was size-based and its three codes were disjoint from the
  hetero set; the fix activates on internal L2 residual heterogeneity.
- Conservation is now graph-density based. The real 14 merges record `x`,
  sizes and `ncut_before`; the maximum `x` is 0.2.
- The split set is 11 component cuts and 3 `fiedler_core` cuts; one code has no
  edges and is unsplittable.
- `H474-7` remains `UNTESTED`: no Recall/ER/margin/Stage3 claim is made.

## Close check (Skill §6.4)

1. Production code implemented: **yes**.
2. Required tests actually executed: **yes**, `43 passed`.
3. Required training completed: **not applicable**; the Issue explicitly
   assigns code acceptance only.
4. Infra boundary: **yes**, `FROZEN`; only the candidate tree and Issue
   evidence changed; no baseline/assets/public-Infra edits.
5. Any executable unfinished task: **no** within the authorized scope.

The candidate remains queued; no Stage2/Stage3 run is claimed.
