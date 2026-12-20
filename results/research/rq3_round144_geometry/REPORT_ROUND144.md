# MotifGraphSID Round 144 — Scale-Free Log-Ratio Relation Order

## 1. Scope, mechanism, and TDD

- Theme: fixed four-group contrast on Amazon-2018 Instruments: A fixed Euclidean ranking baseline; B hyperbolic ranking; C Euclidean ranking + train-only multigranularity relation; D hyperbolic ranking + train-only relation.
- Round 144 mechanism: keep the round-143 isotropic tangent penalty
  $$L_{\mathrm{iso}}=D\left\|\frac{1}{N}Z^\top Z-I_D\right\|_F^2,\quad D=32,\ \text{weight}=1.0,$$
  and replace C/D raw-distance relation loss with the scale-free log-ratio order loss:
  $$L_{\mathrm{rel}}=\frac{1}{L}\sum_{\ell=1}^{5}\mathbb{E}\left[\operatorname{softplus}\!\left(\log\frac{d_{\mathrm{fine}}+\epsilon}{d_{\mathrm{coarse}}+\epsilon}\right)+\operatorname{softplus}\!\left(\log\frac{d_{\mathrm{coarse}}+\epsilon}{d_{\mathrm{inter}}+\epsilon}\right)\right],\ \epsilon=10^{-6},$$
  fixed weight `1.0`, train-only `512` pairs per class per level, RNG seed `42`. B does not use relation supervision.
- Mechanism script/tests: `tools/research/rq3_round144_geometry.py`, `tools/research/tests/test_rq3_round144_geometry.py`.
- TDD: red `ImportError` before implementation (`round144_tdd_red.txt`); green `4 passed in 1.92s` (`round144_tdd_green.txt`). Candidate-tree tests: B `18 passed in 156.21s`, C `18 passed in 156.17s`, D `18 passed in 156.11s`.
- Protocol: Stage2 4 GPU, 1000 epochs, seed 42, global batch 16384; Stage3 150 epochs, beam 20, deterministic `GENREC_COUNT_ONLY` protocol. Candidate trees copied from v3 and change only ARM_NAME, target binding, and wiring identity.
- Target relation loss did not materially decrease: C `1.2913 -> 1.3352`, D `1.2973 -> 1.3228`.

## 2. Fixed reference A (reused; not rerun)

- Arm: `TIGER_2018_motifgraphsid_rq3mg_A_rq`; Stage2 run_id `stage2_56d6cc2e81b9478e8c6f2a591f14d5ff`; SID sha256 `6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c`.
- Stage3: R@5 `0.0799693`, R@10 `0.0996286`, NDCG@5 `0.0669396`, NDCG@10 `0.0732017`, full hits `2468`.
- Evidence: `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json`; `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json`.
- Fixed A Stage2 diagnostics: L1 distinct `49`, L1 Hard ER `0.7997`, L1 positive hit `0.2003`, L2 distinct `4331`, L3 distinct `9451`, L3 collision `0.04747`, Conditional G3 `1.6284` bits; target effective rank `25.314`, mean cosine `0.11481`.

## 3. B–D Stage2 results (section 63 records)

| Group | Arm | Run ID | SID SHA-256 | L1 Hard ER | L1 pos/neg | L1 distinct | L2 distinct | L3 distinct | L3 collision | Conditional G3 (bits) |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| B | `TIGER_2018_motifgraphsid_r144_B_rq` | `stage2_f0c1c6e9f8a248eebeae4cb952df1e0a` | `c4747753103a182103ba111a245e85fd899c4231260cff193d300e9a4f8ded8f` | 0.9108671 | 0.0891329 / 0.0065197 | 253 | 7716 | 9706 | 0.0217698 | 0.4882065 |
| C | `TIGER_2018_motifgraphsid_r144_C_rq` | `stage2_16a422cf4f354579857ec89b627bdb46` | `a873e53eef548c0e08c7d9f5e13474e4524082d4dd22d818377ab478b7ab9d93` | 0.8782900 | 0.1217100 / 0.0122860 | 144 | 6623 | 9646 | 0.0278170 | 0.7921730 |
| D | `TIGER_2018_motifgraphsid_r144_D_rq` | `stage2_c2bd724c757f46668b253361236491c6` | `7b3e6485ae1e00023534c2acd096019f434f717fcf9c8e649f7e2a5f6ac92c7d` | 0.9198692 | 0.0801308 / 0.0063654 | 255 | 7686 | 9690 | 0.0233824 | 0.4968615 |

Metrics records: `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_r144_{B,C,D}_rq/stage2_metrics/<sid_sha256>.json`.

## 4. B–D Stage3 final results and ordering

| Group | test_final | R@5 | R@10 | NDCG@5 | NDCG@10 | Full hits | Result record |
|---|---|---:|---:|---:|---:|---:|---|
| A (fixed) | `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json` | 0.0799693 | **0.0996286** | 0.0669396 | 0.0732017 | 2468 | `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json` |
| B | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r144_B_rq/logs/Amazon_2018_Instruments/Dec-21-2026_04-36-57/test_final.json` | 0.0798482 | **0.0981754** | 0.0678618 | 0.0737831 | 2432 | `results/research/rq3_round144_geometry/stage3_B_result.json` |
| C | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r144_C_rq/logs/Amazon_2018_Instruments/Dec-21-2026_04-59-30/test_final.json` | 0.0794042 | **0.0982965** | 0.0679499 | 0.0740049 | 2435 | `results/research/rq3_round144_geometry/stage3_C_result.json` |
| D | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r144_D_rq/logs/Amazon_2018_Instruments/Dec-21-2026_05-20-47/test_final.json` | 0.0804537 | **0.0979735** | 0.0692263 | 0.0748682 | 2427 | `results/research/rq3_round144_geometry/stage3_D_result.json` |

**Observed ordering: A > C > B > D**
`0.0996286 > 0.0982965 > 0.0981754 > 0.0979735`

- Both required orderings (`D > C > B > A`, `D > B > C > A`) are **NOT satisfied**: fixed A is highest and D is lowest.
- Comparison: v3 R@10 `0.1041095`; all four groups are below v3. B/C/D are below `beh_rq` reference `0.103585`, and above `base_rq` reference `0.0845`.

## 5. Stage4 diagnostics vs `TIGER_2018_motifgraphsid_v3_rq`

All groups have `valid_mask_agreement=1.0`, 9885 valid items. Validation paired top-k deltas are in percentage points; CIs are bootstrap 95% CIs.

| Group | Effrank | Mean cos | Overlap@10 vs v3 | Top-1 Δpp (p; CI) | Top-5 Δpp (p; CI) | Top-10 Δpp (p; CI) |
|---|---:|---:|---:|---|---|---|
| B | 31.9548 | 0.00214 | 0.3887 | +0.4690 (p=6.45e-9; [0.3194, 0.6226]) | +1.8679 (p=6.26e-72; [1.6575, 2.0943]) | +1.8557 (p=4.33e-59; [1.6253, 2.0744]) |
| C | 31.1408 | 0.04700 | 0.4318 | -0.2668 (p=6.16e-6; [-0.3800, -0.1536]) | -0.2426 (p=5.83e-5; [-0.3598, -0.1213]) | -0.0970 (p=0.230; [-0.2467, 0.0648]) |
| D | 31.7673 | 0.00560 | 0.3725 | +0.5579 (p=1.71e-11; [0.4043, 0.7197]) | +2.2115 (p=9.13e-95; [1.9932, 2.4379]) | +2.2237 (p=6.71e-83; [1.9892, 2.4542]) |

SID layer diagnostics vs v3:

- B: L1 distinct `253` collision `0.97450`; L2 `7716` collision `0.22233`; L3 `9706` collision `0.02177`; migration L1 changed `9838/9922` (same `0.00847`), L2 changed `9921`, L3 changed `9922`; validation prefix Δ L1 `-10.2898pp (p=0)`, L2 `-0.1736pp (p=0.0368)`, L3 `-0.3310pp`.
- C: L1 distinct `144` collision `0.98549`; L2 `6623` collision `0.33249`; L3 `9646` collision `0.02782`; migration L1 changed `9297/9922` (same `0.06299`), L2 changed `9919`, L3 changed `9922`; validation prefix Δ L1 `-7.0321pp (p=2.47e-181)`, L2 `+0.2826pp (p=0.0020)`, L3 `-0.3512pp`.
- D: L1 distinct `255` collision `0.97430`; L2 `7686` collision `0.22536`; L3 `9690` collision `0.02338`; migration L1 changed `9890/9922` (same `0.00323`), L2 changed `9922`, L3 changed `9922`; validation prefix Δ L1 `-11.1901pp (p=0)`, L2 `-0.0848pp (p=0.3495)`, L3 `+0.4683pp (p=2.84e-20)`.

## 6. Failure diagnosis and next hypothesis

- Scale-free log-ratio relation loss did not decrease training relation loss for C (`1.2913 -> 1.3352`) or D (`1.2973 -> 1.3228`), and all B–D groups scored below fixed A.
- The isotropic tangent penalty drove target effective rank to `31.1–32.0` (vs fixed A `25.314`) and Stage2 L1 distinct to `144–255` (vs fixed A `49`), with L1 Hard ER `0.878–0.920` (vs fixed A `0.800`); Stage3 L1 hits also dropped sharply (fixed A `21624` vs B/C/D `11707/15533/12399`). This points to rank-flattening / RQ-VAE hierarchy mismatch, not lack of target ranking signal: D again has the strongest target validation top10 gain (`+2.2237pp`, p=6.71e-83) yet the lowest Stage3 R@10.
- Next hypothesis (to be implemented in round 145): remove the global isotropic second-moment penalty that flattens fused directions and instead unfreeze the radial norm of the fused target with a fixed smooth bounded radial parameterization for B–D (Euclidean C as control; hyperbolic B/D retain tangent targets). Keep scale-free relation supervision for C/D and all training protocols fixed; test whether radial hierarchy restores target-to-SID transfer and yields `D > C > B > A` or `D > B > C > A`.

## 7. Artifacts

- Manifest: `results/research/rq3_round144_geometry/manifest.json`
- Verdict: `results/research/rq3_round144_geometry/VERDICT.json`
- Per-group result JSONs: `stage3_B_result.json`, `stage3_C_result.json`, `stage3_D_result.json`
- Stage4 roots:
  - B: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r144_B_rq/TIGER_2018_motifgraphsid_v3_rq/3a6c5ecc52df_5ac79efa7647/`
  - C: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r144_C_rq/TIGER_2018_motifgraphsid_v3_rq/582d290d2507_5ac79efa7647/`
  - D: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r144_D_rq/TIGER_2018_motifgraphsid_v3_rq/97171b482ec9_5ac79efa7647/`
