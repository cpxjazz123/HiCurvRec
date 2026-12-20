# MotifGraphSID Round 143 — Isotropic Tangent Regularization for B–D

## 1. Scope and mechanism

- Theme: fixed four-group contrast on Amazon-2018 Instruments:
  - A: Euclidean + next-item ranking supervision (no multigranularity relation supervision; fixed reused baseline).
  - B: Hyperbolic + next-item ranking supervision.
  - C: Euclidean + next-item ranking supervision + multigranularity relation supervision.
  - D: Hyperbolic + next-item ranking supervision + multigranularity relation supervision.
- Mechanism added on the v3-derived candidate trees for B–D:
  $$L_{\mathrm{iso}} = D\left\|\frac{1}{N}Z^\top Z - I_D\right\|_F^2,$$
  fixed unit weight `1.0`, evaluated on valid unit-norm fused tangent coordinates `Z` (`D=32`). C/D additionally retain the train-only multigranularity distance-order relation loss from RQ3 Experiment 3 (`weight=1.0`, `512` pairs per class per level). The mechanism script and tests are `tools/research/rq3_round143_geometry.py` and `tools/research/tests/test_rq3_round143_geometry.py`.
- TDD evidence: red `2 failed, 1 passed` (`isotropic_second_moment_loss` missing); green `3 passed in 3.33s`; candidate tree tests `B 18 passed in 98.56s`, `C 18 passed in 101.92s`, `D 18 passed in 101.12s`.
- Protocol: Stage2 4 GPU, 1000 epochs, seed 42; Stage3 150 epochs, beam 20, deterministic protocol, `GENREC_COUNT_ONLY` trace mode recorded in `test_final.json`; A fixed reused without retraining.

## 2. Fixed reference A (reused)

- Arm: `TIGER_2018_motifgraphsid_rq3mg_A_rq`
- Stage2 run_id: `stage2_56d6cc2e81b9478e8c6f2a591f14d5ff`
- SID sha256: `6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c`
- Stage3 evidence: `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json`
- Stage3 metrics: R@5 `0.07996932020022607`, R@10 `0.09962861295010496`, NDCG@5 `0.066939568257732`, NDCG@10 `0.0732016657969051`; layer_hits full `2468` (L1 `21624`, L2 `4985`, L3 `3198`).
- Evidence index: `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json`.

## 3. B–D Stage2 results (section 63 records)

| Group | Arm | Run ID | SID SHA-256 | L1 Hard ER | L1 pos hit | L1 neg prob | L1 distinct | L2 distinct | L3 distinct | L3 collision | L3 refinement gain (bits) = Conditional G3 | Metrics file |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B | `TIGER_2018_motifgraphsid_r143_B_rq` | `stage2_75b8b8c73c86436d931b8cc2f74f7c6f` | `6f72c520c38c1fb347ae4fa46f25e1c8c130c72cd4e8519723f2923e2d232db2` | 0.9102212 | 0.0897788 | 0.0065966 | 254 | 7694 | 9708 | 0.0215682 | 0.4934414 | `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_r143_B_rq/stage2_metrics/6f72c520c38c1fb347ae4fa46f25e1c8c130c72cd4e8519723f2923e2d232db2.json` |
| C | `TIGER_2018_motifgraphsid_r143_C_rq` | `stage2_1b14aec045e049f4a4adc1a70528709c` | `07f2f0e4be3b21b497c6ba75a1112d31405de366a556870dda72e932bd28d89d` | 0.8819635 | 0.1180365 | 0.0110299 | 155 | 6912 | 9648 | 0.0276154 | 0.7259416 | `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_r143_C_rq/stage2_metrics/07f2f0e4be3b21b497c6ba75a1112d31405de366a556870dda72e932bd28d89d.json` |
| D | `TIGER_2018_motifgraphsid_r143_D_rq` | `stage2_f2e911636af64d8282ef870568dea71b` | `2a3ec292513ac867533face6a84fe2d8c577e1eb3ad2ac460378214a062776db` | 0.9168012 | 0.0831988 | 0.0063321 | 253 | 7667 | 9686 | 0.0237855 | 0.5033369 | `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_r143_D_rq/stage2_metrics/2a3ec292513ac867533face6a84fe2d8c577e1eb3ad2ac460378214a062776db.json` |

## 4. B–D Stage3 final results and A–D ordering

| Group | Stage3 test_final | R@5 | R@10 | NDCG@5 | NDCG@10 | Full hits (L1/L2/L3) | Result record |
|---|---|---:|---:|---:|---:|---|---|
| A | `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json` | 0.0799693 | **0.0996286** | 0.0669396 | 0.0732017 | 2468 (21624/4985/3198) | `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json` |
| B | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r143_B_rq/logs/Amazon_2018_Instruments/Dec-21-2026_02-53-25/test_final.json` | 0.0811400 | **0.1020103** | 0.0686615 | 0.0753895 | 2527 (11915/3661/3171) | `results/research/rq3_round143_geometry/stage3_B_result.json` |
| C | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r143_C_rq/logs/Amazon_2018_Instruments/Dec-21-2026_03-12-50/test_final.json` | 0.0808574 | **0.1004763** | 0.0688187 | 0.0751515 | 2489 (14891/3989/3181) | `results/research/rq3_round143_geometry/stage3_C_result.json` |
| D | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r143_D_rq/logs/Amazon_2018_Instruments/Dec-21-2026_03-33-42/test_final.json` | 0.0760940 | **0.0963992** | 0.0649651 | 0.0714991 | 2388 (12153/3566/3057) | `results/research/rq3_round143_geometry/stage3_D_result.json` |

Observed ordering: **B > C > A > D**:
$$0.1020103 \;>\; 0.1004763 \;>\; 0.0996286 \;>\; 0.0963992.$$
Required orderings `D > C > B > A` and `D > B > C > A` are **both NOT satisfied** because D is the lowest group. Relative to v3 R@10 `0.1041095`, all three new groups B–D are lower; B/C still beat the fixed A baseline, while D regresses below A.

## 5. Stage4 diagnostics vs `TIGER_2018_motifgraphsid_v3_rq`

All three groups have `valid_mask_agreement=1.0`, 9885 valid items, and target effective rank near 32 (`B 31.9549`, `C 31.1204`, `D 31.7186` vs v3 `25.3140`) with much lower mean pairwise cosine (`B 0.00215`, `C 0.04680`, `D 0.00627` vs v3 `0.11472`). Neighbor overlap@10 vs v3 is `B 0.3894`, `C 0.4312`, `D 0.3683`.

| Group | Target effrank | Mean cos | Overlap@10 vs v3 | Val paired top1 Δpp (p; CI95) | Val paired top5 Δpp (p; CI95) | Val paired top10 Δpp (p; CI95) |
|---|---:|---:|---:|---|---|---|
| B | 31.9549 | 0.00215 | 0.3894 | +0.1698 (p=0.0803; [-0.0041, 0.3559]) | +1.8840 (p=1.65e-73; [1.6778, 2.1064]) | +1.8881 (p=7.04e-62; [1.6617, 2.1025]) |
| C | 31.1204 | 0.04680 | 0.4312 | -0.2830 (p=1.22e-6; [-0.3922, -0.1698]) | -0.2507 (p=3.50e-5; [-0.3679, -0.1294]) | -0.1051 (p=0.196; [-0.2548, 0.0566]) |
| D | 31.7186 | 0.00627 | 0.3683 | +0.5579 (p=1.92e-11; [0.4042, 0.7157]) | +2.2277 (p=6.38e-94; [2.0052, 2.4541]) | +2.2317 (p=1.86e-82; [1.9973, 2.4623]) |

SID layer diagnostics vs v3: global L1/L2/L3 distinct counts are `B 254/7694/9708`, `C 155/6912/9648`, `D 253/7667/9686` (v3 `46/4276/9482`); L3 collision `B 0.02157`, `C 0.02762`, `D 0.02379` (v3 `0.04435`). Paired validation SID prefix hits vs v3: L1 `B -10.225pp (p=0)`, `C -7.399pp (p=2.12e-200)`, `D -10.883pp (p=0)`; L2 `B +0.113pp (p=0.287)`, `C -0.093pp (p=0.337)`, `D +0.291pp (p=0.00582)`; L3 `B -0.379pp (p=1.50e-19)`, `C +0.428pp (p=9.06e-10)`, `D -0.254pp (p=0.000909)`.

## 6. Diagnosis and next hypothesis

D has the strongest paired validation target hits vs v3 at top5/top10 (+2.228/+2.232pp, all highly significant) and target effective rank 31.72, yet its Stage3 R@10 is the lowest (`0.096399`), while B and C beat fixed A. The isotropic tangent penalty produces similarly high-rank, low-cosine targets for B–D, but Stage3 transfer diverges sharply from target validation for D; this points to a quantization/SID readout mismatch for hyperbolic + relation supervision rather than target ranking failure. D also shows the lowest Stage2 L1 positive hit rate (`0.0832`) and the fewest Stage3 full hits (`2388`). The next round should test a quantization-aware/prefix-preserving readout for the hyperbolic relation-supervised target instead of further target-only isotropy tuning.

## 7. Artifacts and commits

- Round 143 manifest: `results/research/rq3_round143_geometry/manifest.json`
- Verdict summary: `results/research/rq3_round143_geometry/VERDICT.json`
- Mechanism commit: `8fb065881`; B/C Stage3 + Stage4 B commit: `27fbe3825`; final D/Stage4 C-D/report commit recorded in `.omp/motifgraphsid-loop-state.json`.
- Stage4 artifact roots:
  - `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r143_B_rq/TIGER_2018_motifgraphsid_v3_rq/b671591fef78_5ac79efa7647/`
  - `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r143_C_rq/TIGER_2018_motifgraphsid_v3_rq/4d9c5f5c3cbc_5ac79efa7647/`
  - `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r143_D_rq/TIGER_2018_motifgraphsid_v3_rq/0fedac5c700c_5ac79efa7647/`
