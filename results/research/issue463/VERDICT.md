# Issue #463 verdict

## Acceptance table

| Requirement | Actual | Evidence | Verdict |
|---|---|---|---|
| Copy baseline file-by-file, record Git SHA and hashes | 13 baseline files copied; baseline `4011972abcdf367763afd372256de036cbe030a1`; candidate hashes and diff recorded | `BASELINE.json`, `CANDIDATE_DIFF.patch` | PASS |
| Known directed graph: chain A→B→C `[+1,0,-1]`, endpoints masked; bidirectional pair `[0,0]`; isolated masked | Exact tests pass | `tests/test_graphasym.py::test_known_directed_chain_and_bidirectional`, `test_mask_and_isolated_node_are_excluded` | PASS |
| Cross-check asym against forward/reverse row counts | `asymmetry()` validates reverse rows against forward column counts and rejects disagreement | `graphasym.py`, tests | PASS |
| Signal is not popularity: Spearman, within-degree variance, direction permutation, degree-replacement sequence | Spearman `-0.002026089362484588`; every populated bucket has `std > 0`; 8,436/9,882 rows change under direction permutation; degree replacement max abs difference `58.2109`, mean `24.0582`, Pearson `-0.2110` | `asym_stats.json`, `asymbar_control.json` | PASS |
| Report actual directed-pair count and the metadata/README differences | actual unique `118,942`; metadata `858,996` (difference `740,054`); README `118,942` (difference `0`) | `asym_stats.json` | PASS |
| `eta=0` L1 cost, three tokens and exported SID bitwise baseline | Baseline and candidate tokens/SID array-equal in the subprocess test | `tests/test_graphasym.py::test_zero_eta_matches_baseline_tokens_and_sid` | PASS |
| `eta=0.01` changes L1 hard choice; finite nonzero encoder and L1-codebook gradients | seed 1306: 3 L1 tokens change; encoder and L1 codebook gradients finite and nonzero | `tests/test_graphasym.py::test_nonzero_bias_changes_l1_and_keeps_l2_l3_tokens` | PASS |
| L2/L3 tokens on the constructed batch equal baseline | seed 1306: 0 L2 and 0 L3 token changes; no L2/L3 assignment bias is configured | same test | PASS (batch-level as specified) |
| Masked rows and `mass_k=0` codes do not create NaN | All-false mask and zero-mass assignment produce finite zero terms | `tests/test_graphasym.py::test_asym_bias_formula_and_zero_mass`, `test_mask_and_zero_mass_do_not_create_nan` | PASS |
| Four-rank DDP smoke | `DDP_OK world=4 loss=1.61590993` | `ddp_smoke.txt` | PASS |
| Export prior cleared before SID; assertions precede writes; mechanism/export fields separate | `clear_asym_prior()` precedes unbiased `get_indices`; `assert_export_consistency` precedes checkpoint/SID writes; `biased_*` namespace tested | `tests/test_graphasym.py::test_clear_precedes_export_and_assertions_precede_writes`, `test_biased_and_export_statistics_do_not_overwrite` | PASS |
| Structure `er = p_share_pos/p_share_neg` calculation/reporting contract | Frozen definition and baseline `0.1012/0.0067/15.07` documented; no training authorized | `CONTRACT.md` | PASS (documented; not executed) |
| No training/Stage3/replay | No Stage2/Stage3 dispatch, no replay, no score read | `RUN_LOG.md` | PASS |

## Source binding

| Path | SHA-256 |
|---|---|
| `stage2_RQ-VAE/TIGER_2018_graphasym_rq/graphasym.py` | `ea1a80063f91369d87293b47306f41743336b043e7f14af676b84bf0c636170e` |
| `.../model/layers.py` | `6e39e7a7ca63a3549e4736592f69bfdad3b1cd4a016b327648fec3aaa6dca21f` |
| `.../model/model.py` | `bda2f3d45890c1a57af2a89a43d9ffe40ea1fa3c17901d3420fc5a269a1c883f` |
| `.../train_rqvae.py` | `a6e966e8dae617ed93561800f41b78939153ad5060bf642f0b012f2b337618c5` |
| `.../tests/test_graphasym.py` | `98f0671e17c4d52d3b404929cfb626f59eb30beb7a3fb35fdee5f8cffc1a1ee2` |
| `.../scripts/asym_stats.py` | `e8f39e25c2e9bb568e789d74818053371301a87110a2b9a52923c3001a519146` |
| `.../scripts/asymbar_control.py` | `aecbc414ec54f2d735c0b103d6b5bfadfebe794459db57c0310a2fa6ec47a7de` |
| `.../scripts/ddp_smoke.py` | `9725528b34603ec80cc6910c4a62e4c14da0e159ab9558712aad07751a063b99` |

Hashes are refreshed after the final source edit; `BASELINE.json` records the
full file set.

## Root-cause / knowledge

- `H4` supported: L1 first-drop is not beam width; 99.67% of L1 first-drop
  targets are outside local rank 20.
- `H5` supported: directed asym is not a simple degree proxy; Spearman with
  `out+in` is `-0.0020`, within-bucket variance is non-zero, and direction
  permutation changes 8,436/9,882 role values.
- `H6` resolved at code level: fixed `eta=0.01` changes L1 hard choices with
  finite gradients on the deterministic batch.
- `H7` refuted as a universal claim: the L1 token change alters the residual in
  general, so L2/L3 tokens can change. Only the Issue's constructed batch-level
  equality is claimed.
- `H8` resolved: export uses the cleared hard rule; biased and export statistics
  occupy separate fields.

## Close check (Skill §6.4)

1. Production code implemented: **yes**.
2. Required tests actually executed: **yes**, `40 passed` in `pytest.txt`.
3. Required training completed: **not applicable**; the Issue explicitly assigns
   code acceptance only and forbids a training task.
4. Infra boundary: **yes**, `FROZEN`; only the candidate tree and Issue evidence
   changed, no baseline/assets/public Infra edits.
5. Any executable unfinished task: **no** within the Issue's authorized scope.

No Recall/Stage3 claim is made. The structure ER is a future-reporting
requirement, not a result of this Issue.
