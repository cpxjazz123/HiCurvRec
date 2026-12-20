# MotifGraphSID Round 145 — Radial-Free Bounded Tangent Targets Without Global Isotropy

## 1. Mechanism and TDD

- Mechanism: disable the global isotropic second-moment penalty (`ISOTROPY_WEIGHT=0.0`) and remove the unit-norm output freeze in B–D; use the existing fixed smooth bounded radial control `apply_norm_control(fuse_normalize=False, max_norm=4.0)`:
  $$z = \operatorname{dir}(u)\cdot 4\tanh(\|u\|/4),$$
  preserving direction and allowing radial norms in `(0,4)`; C retains the same radial freedom as the Euclidean geometry control. C/D retain the train-only scale-free log-ratio relation-order loss (`weight=1.0`, `512` pairs/class/level, `eps=1e-6`); B has no relation supervision. Target generation used deterministic environment `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=42`.
- Mechanism script/tests: `tools/research/rq3_round145_geometry.py`, `tools/research/tests/test_rq3_round145_geometry.py`.
- TDD: red `ImportError: rq3_round145_geometry missing` (`round145_tdd_red.txt`); green `4 passed in 5.07s` (`round145_tdd_green.txt`). Candidate-tree tests: B `18 passed in 10.61s`, C `18 passed in 10.28s`, D `18 passed in 10.45s`.
- Candidate trees copied from v3; per-tree changes: ARM_NAME/guard, target SHA/digest, radial-bounded target contract (replacing unit-norm validation with bounded positive norm validation); no Stage2/Stage3 hyperparameter changes (4 GPU, 1000 epochs, seed 42, global batch 16384; Stage3 150 epochs, beam 20, deterministic).

## 2. Target-training observation (recorded before formal Stage2)

| Group | Space | Relation | Effrank | Mean cos | Norm min / mean / max | Relation loss init -> final | Target test top10 |
|---|---|---|---:|---:|---|---|---:|
| B | hyperbolic | no | 1.2096 | 0.93275 | 0.080 / 3.783 / 3.999 | — | 0.05005 |
| C | euclidean | yes | 22.6291 | 0.08623 | 3.027 / 3.747 / 3.996 | 1.2874 -> 1.3141 | 0.06893 |
| D | hyperbolic | yes | 1.4432 | 0.75859 | 0.325 / 3.378 / 3.944 | 1.2909 -> 1.0746 | 0.05531 |

Radial freedom without angular regulation collapsed B/D angular diversity and inflated norms toward the 4.0 cap. The formal protocol still completed for all B–D groups and the negative result is retained.

## 3. Fixed reference A (reused; not rerun)

- Arm `TIGER_2018_motifgraphsid_rq3mg_A_rq`; Stage2 run_id `stage2_56d6cc2e81b9478e8c6f2a591f14d5ff`; SID sha256 `6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c`.
- Stage3: R@5 `0.0799693`, R@10 `0.0996286`, NDCG@5 `0.0669396`, NDCG@10 `0.0732017`, full hits `2468`.
- Evidence: `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json`; `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json`.
- Fixed A Stage2 record: L1 distinct `49`, L1 Hard ER `0.7997`, L1 pos/neg `0.2003 / 0.0361`, L2 distinct `4331`, L3 distinct `9451`, L3 collision `0.04747`, Conditional G3 `1.6284` bits; target effrank `25.314`, mean cosine `0.11481`.

## 4. B–D Stage2 formal results (§63 records)

| Group | Arm | Run ID | SID SHA-256 | L1 Hard ER | L1 pos/neg | L1/L2/L3 distinct | L3 collision | Conditional G3 |
|---|---|---|---:|---|---|---:|---:|---:|
| B | `TIGER_2018_motifgraphsid_r145_B_rq` | `stage2_879d5b0559894be5998a33b8b9f24b8b` | `9e23fe2c357c5d7a67a03e233fb14fd79a77b74630e09f8f1dd8cd07cdace49f` | 0.0672130 | 0.9327870 / 0.8741382 | 10 / 461 / 7634 | 0.2305987 | 5.1814352 |
| C | `TIGER_2018_motifgraphsid_r145_C_rq` | `stage2_5c690fbb35284b6c8a50b77fc948b033` | `d0d5473c177ed6cc53fa50143eb001713bea340cf08539d20e3ae8c247979438` | 0.8583885 | 0.1416115 / 0.0279988 | 53 / 5046 / 9711 | 0.0212659 | 1.3406722 |
| D | `TIGER_2018_motifgraphsid_r145_D_rq` | `stage2_150538dbcfcf428792789398b8882d2b` | `82a05cc1cb193cd1c4d5a1059ef23b3513a94628fa322d4e401b3538d5060966` | 0.3832149 | 0.6167851 / 0.3942700 | 15 / 1293 / 8027 | 0.1909897 | 4.1783311 |

Metrics records: `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_r145_{B,C,D}_rq/stage2_metrics/<sid_sha256>.json`.

## 5. B–D Stage3 formal results and ordering

| Group | test_final | R@5 | R@10 | NDCG@5 | NDCG@10 | Full hits | Result record |
|---|---|---:|---:|---:|---:|---:|---|
| A (fixed) | `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json` | 0.0799693 | **0.0996286** | 0.0669396 | 0.0732017 | 2468 | `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json` |
| B | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r145_B_rq/logs/Amazon_2018_Instruments/Dec-21-2026_06-18-35/test_final.json` | 0.0752462 | **0.0925238** | 0.0640068 | 0.0695569 | 2292 | `results/research/rq3_round145_geometry/stage3_B_result.json` |
| C | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r145_C_rq/logs/Amazon_2018_Instruments/Dec-21-2026_06-39-51/test_final.json` | 0.0764977 | **0.0947441** | 0.0652799 | 0.0711189 | 2347 | `results/research/rq3_round145_geometry/stage3_C_result.json` |
| D | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r145_D_rq/logs/Amazon_2018_Instruments/Dec-21-2026_07-00-49/test_final.json` | 0.0729453 | **0.0914742** | 0.0610251 | 0.0669448 | 2266 | `results/research/rq3_round145_geometry/stage3_D_result.json` |

**Observed ordering: A > C > B > D**
`0.0996286 > 0.0947441 > 0.0925238 > 0.0914742`

- **`D > C > B > A` NOT satisfied**; **`D > B > C > A` NOT satisfied** (fixed A highest, D lowest).
- Comparison: v3 R@10 `0.1041095`, `beh_rq` reference `0.103585`, `base_rq` reference `0.0845`; all four groups are below v3 and beh_rq, and above base_rq.

## 6. Stage4 diagnostics vs `TIGER_2018_motifgraphsid_v3_rq`

All groups have `valid_mask_agreement=1.0`.

| Group | Effrank | Mean cos | Overlap@10 | Val top-1 Δpp (p; CI) | Val top-5 Δpp (p; CI) | Val top-10 Δpp (p; CI) |
|---|---:|---:|---:|---|---|---|
| B | 1.2096 | 0.93275 | 0.0235 | -1.0148 (p=5.55e-58; [-1.1523, -0.8814]) | -1.7466 (p=1.12e-93; [-1.9124, -1.5566]) | -2.2681 (p=2.95e-103; [-2.4744, -2.0578]) |
| C | 22.6291 | 0.08793 | 0.2742 | -0.9622 (p=2.73e-50; [-1.0957, -0.8328]) | -1.4959 (p=2.79e-46; [-1.7021, -1.2815]) | -1.4231 (p=2.42e-30; [-1.6617, -1.1806]) |
| D | 1.4432 | 0.73193 | 0.1249 | -0.9137 (p=1.91e-41; [-1.0472, -0.7762]) | -1.2250 (p=6.89e-25; [-1.4596, -0.9985]) | -1.2250 (p=4.44e-20; [-1.4879, -0.9622]) |

- **SID collisions**: B L1 `10 / 0.99899`, L2 `461 / 0.95354`, L3 `7634 / 0.23060`; C L1 `53 / 0.99466`, L2 `5046 / 0.49143`, L3 `9711 / 0.02127`; D L1 `15 / 0.99849`, L2 `1293 / 0.86968`, L3 `8027 / 0.19099`.
- **Bucket migration vs v3**: B L1 same `0.04183` (changed `9507`), L2/L3 changed `9922`; C L1 same `0.02298` (changed `9694`), L2 changed `9920`, L3 changed `9922`; D L1 same `0.04374` (changed `9488`), L2/L3 changed `9922`.
- **Validation SID prefix hits vs v3**: B L1 `+74.0756pp (p=0)` (trivial L1 collapse), L2 `+4.5132pp (p=4.08e-188)`, L3 `+1.9902pp (p=1.11e-121)`; C L1 `-5.0420pp (p=5.87e-89)`, L2 `-0.8397pp (p=2.07e-26)`, L3 `-0.7791pp`; D L1 `+42.4754pp (p=0)` (trivial L1 collapse), L2 `+3.6695pp (p=2.52e-136)`, L3 `+0.2543pp (p=1.02e-4)`.
- Stage4 roots:
  - B: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r145_B_rq/TIGER_2018_motifgraphsid_v3_rq/c58d46f09c40_5ac79efa7647/`
  - C: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r145_C_rq/TIGER_2018_motifgraphsid_v3_rq/f8a57346df99_5ac79efa7647/`
  - D: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r145_D_rq/TIGER_2018_motifgraphsid_v3_rq/24c4f5cfc2fc_5ac79efa7647/`

## 7. Failure diagnosis and next hypothesis

Removing the global isotropic penalty while passing raw unnormalized fused vectors through bounded radial control caused angular collapse in B/D: effrank `1.21/1.44`, mean cosine `0.933/0.732`, norm means `3.78/3.38` near the 4.0 cap, and Stage3 R@10 fell to `0.0925/0.0915`. C retained angular diversity (`effrank 22.63`) but its target validation and Stage3 also degraded. Relation loss decreased for D (`1.2909 -> 1.0746`) but did not improve downstream ranking. The radial-free direction was too extreme because direction and radial magnitude were coupled in the raw output.

Next hypothesis (round 146): **decouple direction and radius**. Keep the v3 unit-normalized angular direction `u_i` for ranking/relation/angular diversity (no global isotropic penalty), and learn a separate bounded per-item radial scalar `r_i = 4*tanh(s_i/4)` applied as `z_i = r_i * u_i` in tangent coordinates; C receives the same radial parameterization as the Euclidean control, B/D use hyperbolic tangent distances, C/D retain train-only scale-free relation supervision, and deterministic target generation remains fixed. Test whether radial freedom without angular collapse yields `D > C > B > A` or `D > B > C > A`.

## 8. Artifacts

- Manifest: `results/research/rq3_round145_geometry/manifest.json`
- Verdict: `results/research/rq3_round145_geometry/VERDICT.json`
- Per-group results: `stage3_B_result.json`, `stage3_C_result.json`, `stage3_D_result.json`
