# Issue #466 verdict

## Acceptance table

| Requirement | Actual | Evidence | Verdict |
|---|---|---|---|
| Copy baseline file-by-file; record SHA/hashes/diff | baseline `eb618fcc0`; candidate hashes and diff recorded | `BASELINE.json`, `CANDIDATE_DIFF.patch` | PASS |
| Known truss: K4 all 1; K1,3 center 0; triangle+leaf `0<truss<1`; `deg<2` masked | Exact tests pass | `tests/test_graphtruss.py::test_known_truss_k4_k13_and_triangle_leaf` | PASS |
| Not degree/popularity | truss-degree Spearman `0.41413104730520517`; non-zero within-degree std; degree replacement changes trussbar | `truss_stats.json`, `trussbar_control.json` | PASS |
| Not the same as tau | truss-tau Spearman `0.9312293850581871 < 1` | `truss_stats.json` | PASS |
| Edge-support permutation control | 9,771/9,882 rows change; mean |Δ| `2.756251`, max `101.0` | `truss_stats.json` | PASS |
| Zero eta: L2 cost, three tokens and SID equal baseline | subprocess token/SID array equality | `test_zero_eta_matches_baseline_tokens_and_sid` | PASS |
| Nonzero eta: L2 hard change; finite encoder/L2-codebook gradients | seed 5, eta `0.01`: 2 L2 tokens change; encoder and L2 codebook gradients finite/nonzero | `test_nonzero_bias_changes_l2_and_keeps_l1_l3` | PASS |
| L1/L3 token equal on that batch | seed 5: 0 L1 and 0 L3 changes; no L1/L3 bias | same test | PASS |
| Masked rows and `mass_k=0` no NaN | all-false mask and zero-mass assignment finite zeros | `test_truss_bias_formula_and_zero_mass`, `test_mask_and_zero_mass_do_not_create_nan` | PASS |
| Four-rank DDP smoke | `DDP_OK world=4 loss=0.03788626` | `ddp_smoke.txt` | PASS |
| Export clear/assertions; biased and export namespaces separate | prior cleared before unbiased `get_indices`; assertions before writes; `biased_*` namespace tested | `test_export_statistics_and_biased_namespace`, `test_trainer_wiring_and_constants` | PASS |
| Structure ER and L1/L2 rank reporting contract | frozen definition and baseline `0.1012/0.0067/15.07` documented; no training | `CONTRACT.md` | PASS (documented; not executed) |
| No loss/pairing/new L1/L3 term | only L2 assignment bias; forward/loss untouched | `CANDIDATE_DIFF.patch`, tests | PASS |
| No training/Stage2/Stage3/replay | none executed; queue respected | `RUN_LOG.md` | PASS |

## Source binding

| Path | SHA-256 |
|---|---|
| `stage2_RQ-VAE/TIGER_2018_graphtruss_rq/graphtruss.py` | `055ed7e4f552c7a493ea7f1251cfb91d3c6b8c0f2463e580987112a1dd34e8fd` |
| `.../model/layers.py` | `03d01a276cbca49d7c304b5f0c8e8a76b9ab1c8df2b318ddba568e205f9f3a7a` |
| `.../model/model.py` | `9bcf11472b3c630a41fba3e5d50f859cac60f98aa1c461d6f64e5e1fef490543` |
| `.../train_rqvae.py` | `010e4bb59842e6b5f9778fbdd726cb89bc3acd183ce19f76270d23a84b8d83c2` |
| `.../tests/test_graphtruss.py` | `cf6300ef4372561949f929d9dc2af8e32fff4ad8cffd434baf0edd73c5d8ac58` |
| `.../scripts/truss_stats.py` | `e918ac66eec0d4fb3fcb06911607a7c98f6b002c3ba9fd3b230b7c43d804b30b` |
| `.../scripts/trussbar_control.py` | `9102cc3af9b0218af34649b6987ec2c86fdc42b7c2aa369e8f541b3ae8026002` |
| `.../scripts/ddp_smoke.py` | `c87065b0a4fdf084782272fc30b3c04818befb25273a38744ec0ea3db1dc19d4` |

`BASELINE.json` records the complete candidate file set and baseline hashes.

## Root-cause / knowledge

- `H2` refuted: truss is not only degree; Spearman `0.4141`, within-bucket
  variance, and degree replacement differ.
- `H3` refuted: truss and tau are related but not identical; Spearman `0.9312`.
- `H4` resolved: fixed `eta=0.01` changes L2 hard choices with finite gradients.
- `H5` unresolved/untested: no training or Recall/ER result is claimed.
- Export after clearing the prior is verified.

## Close check (Skill §6.4)

1. Production code implemented: **yes**.
2. Required tests actually executed: **yes**, `37 passed`.
3. Required training completed: **not applicable**; the Issue assigns code
   acceptance only and no training task.
4. Infra boundary: **yes**, `FROZEN`; only candidate tree and Issue evidence
   changed.
5. Any executable unfinished task: **no** within the authorized scope.

The candidate remains queued; no Stage2/Stage3 claim is made.
