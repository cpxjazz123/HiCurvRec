# Issue #471 verdict

## Acceptance table

| Requirement | Actual | Evidence | Verdict |
|---|---|---|---|
| Copy baseline file-by-file; record Git SHA, hashes and diff | 13 baseline files; baseline commit `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a`; candidate hashes and diff recorded | `stage2_RQ-VAE/TIGER_2018_graphcut_rq/BASELINE.json`, `CANDIDATE_DIFF.patch` | PASS |
| K5+K5 one bridge must split 5+5, cross=1, ncut=2/21 | exact known-answer test passes | `tests/test_known_answers.py::test_two_cliques_with_one_bridge` | PASS |
| K1,3 star plus isolated node: deterministic side and isolate record | isolate `[4]`, complete assignment, non-empty sides | `test_star_with_isolated_node_records_the_isolate` | PASS |
| Deterministic same input/seed | two runs bitwise equal; center SHA stable | `test_centers_are_deterministic_and_zero_path_matches_baseline_kmeans` | PASS |
| Zero-structure path equals baseline KMeans | threshold above max gives direct `KMeans(...).cluster_centers_` bitwise | same test; `test_threshold_control_switches_the_branch` | PASS |
| Center count exactly 256; no duplicate centers | real run: 3 splits, 3 merges, 256 centers, 0 duplicate pairs, min distance `0.002628891140318273` | `init_evidence.json`; `test_one_overloaded_cluster_splits_and_total_stays_fixed` | PASS |
| Loss/quantization/coordinate/gradient path unchanged | loss `0.060221944004297256` both; quant and coordinate equal; gradient norms equal, norm sum `0.3151230323148251` | `loss_invariance.json`, `test_loss_and_gradient_equal_after_equivalent_initialization` | PASS |
| Real initialization metadata | 9,892 rows; T=155; overloaded `[82,122,183]`; 3 splits; centers SHA `cf09abef75f04256911a546d58b30a2b6c09b340a0228968760700a1550dff4c` | `init_evidence.json` | PASS |
| Initialization saved for checkpoint reproduction | `graphcut_init.json` path, threshold, overloaded, splits, merged/unsplittable, centers SHA in trainer; summary repeats fields | `train_rqvae.py`; `test_trainer_wiring_and_fixed_constants` | PASS (code path) |
| Four-rank DDP smoke | `DDP_OK world=4 loss=0.03847298 mode=normalized_cut splits=3 centers=8` | `ddp_smoke.txt` | PASS |
| Structure ER / L1 margin / SID distribution contract | frozen `er=pos/neg`, GraphCoord reference `0.1012/0.0067/15.07`, L1 rank/margin/SID row contract documented; not executed | `CONTRACT.md` | PASS (documented; no training) |
| No new loss, assignment bias, pairing, curvature or L2/L3 structure term | only initialization methods and trainer wiring change; forward/loss untouched | `CANDIDATE_DIFF.patch`, tests | PASS |
| No training/Stage2/Stage3/replay/SID export | none executed; queue statement honored | `RUN_LOG.md` | PASS |

Tests: `41 passed` in `pytest.txt` (all candidate tests, including copied baseline tests).

## Source binding

| Path | SHA-256 |
|---|---|
| `stage2_RQ-VAE/TIGER_2018_graphcut_rq/graphcut.py` | `ab7de60196beb1d9f6c004106f1892db926b756eb241373010375a36e66ad46e` |
| `.../graphcut_reference.py` | `72bbd81446344a292820951e138fffe2cd4e925f1f83591d1817276ea0d98774` |
| `.../model/layers.py` | `b074fee007e246e7ac6418a3d94dd73ac2d75528e8414fcc682258d8086800e3` |
| `.../model/model.py` | `8f571c86b4ea718ffb506bfca746f84fc2592ffec8c77c7c95d9f01a2113d133` |
| `.../train_rqvae.py` | `3053d906e1f9638668a226feecb4ed7be3e739054b8e218b50ae8dfb260a8cd6` |
| `.../tests/test_graphcut.py` | `d6fed4a2f78cc9a53a3121bdf325a540504ae42fc5a2b1f5e6aac18da05340a6` |
| `.../tests/test_known_answers.py` | `8024add17035e52d7337373859caa55f2b6f6a5d42a114a1b42676e62cb6a82c` |
| `.../tests/test_reference.py` | `f302b11b4c556e7b955b0f34c524ec7eef78b16b760d7300cfd6189d8992d308` |
| `.../tests/test_mutation.py` | `3c6284db779475a6724fe98f6886000f69c34a53923a90ef5b941502cb0ef8fd` |
| `.../scripts/ddp_smoke.py` | `7ec597b733dea295692233a71785093b5fc9dd8b78472a6f3add9340cd477ee7` |
| `.../scripts/loss_invariance.py` | `b0ffd5899c7205fd3a08337313b25b435cd7ea633b1b6c2f6915e754c521fb8e` |
| `.../scripts/init_evidence.py` | `2411cfc950a01791b35aae6359e9d456e139a7717b2dc2f57edea13eb6ed5207` |

`MODULE_CHECKS.json` repeats the paths, hashes, commands, exit codes and logs.

## Root cause / knowledge

- The exact baseline KMeans has three over-threshold memberships (`166/156/162`
  rows at `T=155`), so the split has a concrete target.
- The real induced subgraphs are fragmented; the recorded component cut has
  zero cross edges and is the normalized-cut optimum for those degenerate
  graphs. Connected hand graphs exercise the Fiedler path.
- The split changes only initialization; loss, quantization, coordinate
  readout and gradient norms are bitwise equal for equivalent initialization.
- H471-6 remains `UNTESTED`: no Recall, collision, ER, margin or Stage3 claim
  is made without the queued training.

## Close check (Skill §6.4)

1. All production code implemented: **yes**.
2. Required tests actually executed: **yes**, `41 passed`.
3. Required training completed: **not applicable**; the Issue explicitly
   assigns code acceptance only and no training task.
4. Infra boundary: **yes**, `FROZEN`; only the candidate tree and Issue
   evidence changed; no baseline/assets/public-Infra edits.
5. Any executable unfinished task: **no** within the authorized scope.

The candidate remains queued behind `graphtri` → `graphcore` → `graphasym` →
`graphdisp` → `graphtruss` → `graphprom`; no Stage2/Stage3 score is claimed.
