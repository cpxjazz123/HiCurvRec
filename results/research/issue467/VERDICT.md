# Issue #467 verdict

## Acceptance table

| Requirement | Actual | Evidence | Verdict |
|---|---|---|---|
| Copy baseline file-by-file; record SHA/hashes/diff | candidate copied; hashes/diff recorded | `BASELINE.json`, `CANDIDATE_DIFF.patch` | PASS |
| Known prominence: K1,3 center 1/leaves masked; K4 all 0; equal-degree neighbours 0; `deg<2` masked | exact tests | `test_graphprom.py::test_known_prominence` | PASS |
| Not degree/popularity | prom-degree Spearman `0.85957091`; non-zero within-degree std; degree replacement differs | `prom_stats.json`, `prombar_control.json` | PASS |
| Not tau/truss | prom-tau `0.06570437`; prom-truss `0.23973208` | `prom_stats.json` | PASS |
| Degree-label permutation control | 9,283/9,842 compared rows change; mean |Δ| `0.47385`, max `26.0878` | `prom_stats.json` | PASS |
| Zero eta: L3 cost, tokens, SID equal baseline | subprocess token/SID array equality | `test_zero_eta_matches_baseline_tokens_and_sid` | PASS |
| Nonzero eta changes L3; finite encoder/L3-codebook gradients | seed 0: 7 L3 tokens change; encoder and L3 codebook finite/nonzero | `test_nonzero_bias_changes_l3_and_keeps_l1_l2` | PASS |
| L1/L2 tokens equal on that batch | seed 0: 0 L1 and 0 L2 changes | same test | PASS |
| Masked rows/`mass_k=0` no NaN | finite zero terms | `test_prom_bias_formula_and_zero_mass`, `test_mask_and_zero_mass_do_not_create_nan` | PASS |
| Four-rank DDP smoke | `DDP_OK world=4 loss=0.03789141` | `ddp_smoke.txt` | PASS |
| Export clear/assertions; biased/export separate | prior cleared before export; assertions; separate namespace | tests/source | PASS |
| ER + conditional L3 + L3 rank reporting contract | definition and baseline values documented; no training | `CONTRACT.md` | PASS (documented) |
| No loss/pairing/L1/L2 structural term | only L3 assignment bias | diff/tests | PASS |
| No training/Stage3/replay | none executed | `RUN_LOG.md` | PASS |

## Source binding

| Path | SHA-256 |
|---|---|
| `stage2_RQ-VAE/TIGER_2018_graphprom_rq/graphprom.py` | `52d77b473b95110b791251b5cd412d8378bd27463ad7174725fed0269c4e5440` |
| `.../model/layers.py` | `1c6681c4879214da27a45ed0f53a3e7c7781e6db29bab1485ff5884c086d14b5` |
| `.../model/model.py` | `189b089250b333d09be2f9b3e3123b21a9d5050808484477793b071f09140429` |
| `.../train_rqvae.py` | `7e22a723a0c29e320ac032ce423e6d9ad2680b0f71cdca9c038dc77eed87ab48` |
| `.../tests/test_graphprom.py` | `7754ac0fd4c52d26d7e7a48bfc7cf01205ad2a9748cbccba2b84d418a10dff03` |
| `.../scripts/prom_stats.py` | `7b5d1c6065853e970da41888431088e76200a153cd93a60defcd0dd213968ca8` |
| `.../scripts/prombar_control.py` | `8b667b11222998ef9448d4cbb374fc0cbb02bb1e63cd1aa92b404afb623c5634` |
| `.../scripts/ddp_smoke.py` | `81af6adc82cdca179f5c401942c93796a18a8923f6e4f54638f6c08aaa818ea1` |

## Knowledge

- Prominence is related to degree (0.86) but not identical; within-degree
  variance and degree replacement are reported.
- It is clearly not tau (0.066) or truss (0.240).
- Fixed `eta=0.01` changes L3 hard choices with finite gradients and leaves
  L1/L2 untouched on the constructed batch.
- No Recall, ER or conditional-L3 result is claimed.

## Close check (Skill §6.4)

1. Production code implemented: **yes**.
2. Required tests executed: **yes**, `37 passed`.
3. Training completed: **not applicable**; code acceptance only.
4. Infra boundary: **yes**, `FROZEN`.
5. Executable unfinished task: **no** within authorized scope.
