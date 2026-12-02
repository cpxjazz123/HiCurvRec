# Issue #465 verdict

## Acceptance table

| Requirement | Actual | Evidence | Verdict |
|---|---|---|---|
| Copy baseline file-by-file; record Git SHA, hashes and diff | 13 baseline files; baseline `eb618fcc0a3bb615437b0b4804f6022cab953b5f`; candidate hashes/diff recorded | `BASELINE.json`, `CANDIDATE_DIFF.patch` | PASS |
| Known dispersion: K1,3 center 0; neighbour degrees `{1,5}` gives `2/3`; `deg<2` masked | Exact tests pass | `tests/test_graphdisp.py::test_known_dispersion_k13_mixed_and_mask` | PASS |
| Cross-check degrees and full graph | 9,922 nodes; 9,882 valid; 40 masked; 9 isolated; degree/row-count cross-check | `disp_stats.json`, tests | PASS |
| Not a popularity proxy: Spearman, within-degree variance, neighbour permutation, degree replacement | Spearman `0.46699579788221274`; bucket std non-zero; local multiset permutation 0/9,882 rows (max `8.88e-16`); global degree-label permutation 9,882/9,882 rows, mean `0.468611`; degree replacement 6,326/9,882 | `disp_stats.json` | PASS |
| Largest-remainder quotas | `[1,1,1,1] -> [64,64,64,64]`; `[1,2,3,4] -> [26,51,77,102]` | `tests/test_graphdisp.py::test_quota_largest_remainder` | PASS |
| Deterministic same-input/same-seed centers | Two runs bitwise equal; centers SHA stable | `test_stratified_centers_deterministic_and_single_fallback` | PASS |
| Zero-structure path equals baseline KMeans | Constant `disp` uses single layer over all rows; centers equal direct `KMeans(n_init="auto", random_state=42)`; custom init with baseline centers gives equal three-level weights/tokens | `test_single_layer_includes_invalid_rows_like_baseline`, `test_custom_first_centers_match_baseline_initialization` | PASS |
| Loss/gradient path unchanged | Loss `0.060221944004297256` both paths; quantization and coordinate losses equal; gradient norms equal; norm sum `0.3151230323148251` | `loss_invariance.json`, `test_loss_and_gradient_equal_after_equivalent_initialization` | PASS |
| Real initialization metadata | 9,892 train rows / 9,871 valid; four layers `[2468,2467,2468,2468]`; quotas/actual `[64,64,64,64]`; fallbacks `[0,0,0,0]`; centers SHA `219fa203dc67d0ade395dda53f1713a5d77d8071dcc170311a9102c8554771be` | `init_evidence.json` | PASS |
| Initialization saved for checkpoint reproducibility | `graphdisp_init.json` written with graph/train/disp/mask hashes, boundaries, counts, quotas, actual/fallback, KMeans config and centers SHA; checkpoint/summary repeat key fields | `train_rqvae.py`; `test_trainer_wiring` | PASS (code path) |
| Four-rank DDP smoke | `DDP_OK world=4 loss=0.03865421 mode=four_layer` | `ddp_smoke.txt` | PASS |
| Structure ER and first-layer margin reporting contract | Frozen `pos/neg/er` definition and GraphCoord reference `0.1012/0.0067/15.07` documented; not executed | `CONTRACT.md` | PASS (documented; no training) |
| No loss term, assignment bias, pairing or new Stage3 path | Only initialization methods added; forward/loss untouched | `CANDIDATE_DIFF.patch`, tests | PASS |
| No training/Stage2/Stage3/replay | None executed; queue statement honored | `RUN_LOG.md` | PASS |

## Source binding

| Path | SHA-256 |
|---|---|
| `stage2_RQ-VAE/TIGER_2018_graphdisp_rq/graphdisp.py` | `187257a3a66b6efe275b8f7c7c69acba70035cdc3918d2a194a6e330ccbfd453` |
| `.../model/layers.py` | `b074fee007e246e7ac6418a3d94dd73ac2d75528e8414fcc682258d8086800e3` |
| `.../model/model.py` | `8f571c86b4ea718ffb506bfca746f84fc2592ffec8c77c7c95d9f01a2113d133` |
| `.../train_rqvae.py` | `99eea995ce40dec49d31a23e80d7bf6018e66a649271334ffba638cfed0112d6` |
| `.../tests/test_graphdisp.py` | `41b839c64c0201d614809d9dfaab215f8268a598f68e7f94e6aaf80ef089fb63` |
| `.../scripts/disp_stats.py` | `6a528612f61e9e3196c4811a5a72508c42d440665c1ee2ae7ed76e3bb001f64a` |
| `.../scripts/init_evidence.py` | `2704afe167b64274ea86c193cd113d952b2a95114008f62166a0dd8aa393f3bd` |
| `.../scripts/loss_invariance.py` | `9cfdcbeeee201b660a9a9459b14233be51c82a6a694447202ce9e7425f8e9a8f` |
| `.../scripts/ddp_smoke.py` | `0e43b95d207c14f715a05ba8eb8817ade2145326a025975b5eacc64e7cf24c05` |

`BASELINE.json` records the complete candidate file set and baseline hashes.

## Root-cause / knowledge

- `H1` remains supported: L1 first-drop is a coarse representation/ordering
  failure, not a beam-width artifact.
- `H3` refuted: degree replacement changes 6,326/9,882 four-layer assignments,
  so the dispersion strata are not just degree buckets.
- `H4` refuted: local neighbour-label permutation preserves the per-row degree
  multiset and changes 0 rows.
- `H5` resolved: equivalent initialization leaves loss, quantization,
  coordinate readout and gradient norms equal.
- `H6` resolved: constant dispersion falls back to baseline KMeans bitwise.
- `H7` remains `UNTESTED`: no training, Recall, collision or structure ER claim
  is made by this Issue.

## Close check (Skill §6.4)

1. Production code implemented: **yes**.
2. Required tests actually executed: **yes**, `37 passed` in `pytest.txt`.
3. Required training completed: **not applicable**; the Issue explicitly assigns
   code acceptance only and no training task.
4. Infra boundary: **yes**, `FROZEN`; only the candidate tree and Issue evidence
   changed; no baseline/assets/public Infra edits.
5. Any executable unfinished task: **no** within the Issue's authorized scope.

The candidate remains queued; no Stage2/Stage3 claim is made.
