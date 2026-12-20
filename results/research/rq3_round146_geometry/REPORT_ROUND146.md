# MotifGraphSID Round 146 — Decoupled Direction-Radius Bounded Tangent Targets

## 1. Mechanism and TDD

- Mechanism: restore v3 unit-normalized angular directions `u_i` from `ControlledViewFusion(fuse_normalize=True)` while keeping the global isotropic second-moment penalty disabled (`ISOTROPY_WEIGHT=0.0`). Add an independently learned per-item positive bounded radial scalar `r_i = 4*sigmoid(s_i)`, initialized at `r_i=1` (`s_i=log(1/3)`), and construct the fixed tangent target `z_i = r_i * u_i` (invalid rows zeroed). C uses the identical radial parameterization as Euclidean geometry control; hyperbolic B/D use tangent coordinates; C/D retain train-only scale-free log-ratio relation order supervision (`weight=1.0`, 512 pairs/class/level, `eps=1e-6`); B has no relation supervision.
- Deterministic target environment: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=42`.
- Script/tests: `tools/research/rq3_round146_geometry.py`, `tools/research/tests/test_rq3_round146_geometry.py`.
- TDD: red `ImportError` before implementation (`round146_tdd_red.txt`); green `5 passed in 2.20s` (`round146_tdd_green.txt`). Candidate trees: B/C/D `18 passed in 81.21s` each.
- Candidate trees copied from v3; per-tree changes only ARM_NAME/guard, target binding, bounded positive target-norm validation (replacing unit-norm freeze), and wiring identity test. No Stage2/Stage3 hyperparameter changes: 4 GPU, 1000 epochs, seed 42, global batch 16384; Stage3 150 epochs, beam 20, deterministic.

## 2. Target-training observation (before formal Stage2)

| Group | Space | Relation | Effrank | Mean cos | Norm min / mean / max | Relation loss init -> final | Target test top10 |
|---|---|---|---:|---:|---|---|---:|
| B | hyperbolic | no | 4.6223 | 0.15019 | 0.083 / 1.420 / 3.898 | — | 0.07136 |
| C | euclidean | yes | 5.1025 | 0.53304 | 0.196 / 1.162 / 3.283 | 1.2741 -> 0.6932 | 0.05179 |
| D | hyperbolic | yes | 2.8552 | 0.54741 | 0.127 / 1.005 / 3.057 | 1.2800 -> 0.6013 | 0.04295 |

The relation loss decreased substantially for C/D, but angular diversity still collapsed relative to unit-direction v3 targets (low effrank / high mean cosine), and target ranking remained weak. Formal B–D Stage2/Stage3 completed regardless.

## 3. Fixed reference A (reused; not rerun)

- Arm `TIGER_2018_motifgraphsid_rq3mg_A_rq`; Stage2 run_id `stage2_56d6cc2e81b9478e8c6f2a591f14d5ff`; SID sha256 `6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c`.
- Stage3: R@5 `0.0799693`, R@10 `0.0996286`, NDCG@5 `0.0669396`, NDCG@10 `0.0732017`, full hits `2468`.
- Evidence: `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json`; `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json`.

## 4. B–D Stage2 formal results (§63 records)

| Group | Arm | Run ID | SID SHA-256 | L1 Hard ER | L1 pos/neg | L1/L2/L3 distinct | L3 collision | Conditional G3 |
|---|---|---|---:|---|---|---:|---:|---:|
| B | `TIGER_2018_motifgraphsid_r146_B_rq` | `stage2_33b7ca1224a94f02b5544ca547836865` | `fd363c6d47030a57f240f7ed6686bf761890ddebf94eae00f84a73f235eb2347` | 0.8800662 | 0.1199338 / 0.0095349 | 150 / 5984 / 9753 | 0.0170329 | 0.9884893 |
| C | `TIGER_2018_motifgraphsid_r146_C_rq` | `stage2_ff6f7ed463dd440285820162a0e3d142` | `47c7110c0d4e1904c88417a390f4dbab3af3a870c164cfab850a1757b2efb854` | 0.8296060 | 0.1703940 / 0.0648397 | 37 / 2327 / 9123 | 0.0805281 | 2.7722657 |
| D | `TIGER_2018_motifgraphsid_r146_D_rq` | `stage2_4414860632ce4950bbf5f51a1a46a3ed` | `bddd92c15fbfb4990a802624af2b10a024b712a9956441daea4e3a5858bc9229` | 0.8160423 | 0.1839577 / 0.0789833 | 35 / 2145 / 9046 | 0.0882887 | 2.8875174 |

Metrics records: `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_r146_{B,C,D}_rq/stage2_metrics/<sid_sha256>.json`.

## 5. B–D Stage3 formal results and ordering

| Group | test_final | R@5 | R@10 | NDCG@5 | NDCG@10 | Full hits | Result record |
|---|---|---:|---:|---:|---:|---:|---|
| A (fixed) | `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json` | 0.0799693 | **0.0996286** | 0.0669396 | 0.0732017 | 2468 | `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json` |
| B | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r146_B_rq/logs/Amazon_2018_Instruments/Dec-21-2026_07-44-35/test_final.json` | 0.0710883 | **0.0898595** | 0.0599662 | 0.0659709 | 2226 | `results/research/rq3_round146_geometry/stage3_B_result.json` |
| C | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r146_C_rq/logs/Amazon_2018_Instruments/Dec-21-2026_08-05-42/test_final.json` | 0.0714113 | **0.0875989** | 0.0600257 | 0.0651800 | 2170 | `results/research/rq3_round146_geometry/stage3_C_result.json` |
| D | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r146_D_rq/logs/Amazon_2018_Instruments/Dec-21-2026_08-26-53/test_final.json` | 0.0721783 | **0.0879622** | 0.0607263 | 0.0657987 | 2179 | `results/research/rq3_round146_geometry/stage3_D_result.json` |

**Observed ordering: A > B > D > C**
`0.0996286 > 0.0898595 > 0.0879622 > 0.0875989`

- **`D > C > B > A` NOT satisfied**; **`D > B > C > A` NOT satisfied**.
- Comparison: v3 R@10 `0.1041095`, `beh_rq` reference `0.103585`, `base_rq` reference `0.0845`; all four groups are below v3 and beh_rq, and above base_rq.

## 6. Stage4 diagnostics vs `TIGER_2018_motifgraphsid_v3_rq`

All groups `valid_mask_agreement=1.0`.

| Group | Effrank | Mean cos | Overlap@10 | Val top-1 Δpp (p; CI) | Val top-5 Δpp (p; CI) | Val top-10 Δpp (p; CI) |
|---|---:|---:|---:|---|---|---|
| B | 4.6223 | 0.28485 | 0.1275 | +0.5094 (p=1.15e-6; [0.3233, 0.7156]) | +2.3045 (p=5.45e-78; [2.0539, 2.5471]) | +2.0498 (p=1.21e-50; [1.7870, 2.3086]) |
| C | 5.1025 | 0.75696 | 0.0400 | -0.9946 (p=6.40e-55; [-1.1280, -0.8612]) | -2.1428 (p=1.11e-104; [-2.3692, -1.9204]) | -2.6563 (p=1.57e-116; [-2.8867, -2.4258]) |
| D | 2.8552 | 0.78896 | 0.0345 | -1.0188 (p=7.27e-59; [-1.1563, -0.8854]) | -2.1954 (p=6.56e-112; [-2.4056, -1.9689]) | -2.6199 (p=1.85e-110; [-2.8627, -2.3812]) |

- **SID collisions**: B L1 `150 / 0.98488`, L2 `5984 / 0.39690`, L3 `9753 / 0.01703`; C L1 `37 / 0.99627`, L2 `2327 / 0.76547`, L3 `9123 / 0.08053`; D L1 `35 / 0.99647`, L2 `2145 / 0.78381`, L3 `9046 / 0.08829`.
- **Bucket migration vs v3**: B L1 same `0.00917` (changed `9831`), L2/L3 changed `9922`; C L1 same `0.00191` (changed `9903`), L2/L3 changed `9922`; D L1 same `0.01613` (changed `9762`), L2/L3 changed `9922`.
- **Validation SID prefix hits vs v3**: B L1 `-7.2098pp (p=2.29e-138)`, L2 `-0.6661pp (p=1.01e-13)`, L3 `-0.4158pp`; C L1 `-2.1637pp (p=3.91e-12)`, L2 `+0.5853pp (p=5.69e-7)`, L3 `+0.5571pp (p=4.11e-11)`; D L1 `-0.8074pp (p=0.0105)`, L2 `+0.7508pp (p=5.96e-11)`, L3 `-0.7953pp`.
- Stage4 roots:
  - B: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r146_B_rq/TIGER_2018_motifgraphsid_v3_rq/aff35d641f38_5ac79efa7647/`
  - C: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r146_C_rq/TIGER_2018_motifgraphsid_v3_rq/5bf6f5fd0a44_5ac79efa7647/`
  - D: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r146_D_rq/TIGER_2018_motifgraphsid_v3_rq/eb0ca6329fb5_5ac79efa7647/`

## 7. Failure diagnosis and next hypothesis

Decoupling the radial scalar strongly reduced the C/D relation loss (C `1.2741 -> 0.6932`, D `1.2800 -> 0.6013`), but both angular diversity and radial diversity still collapsed under the ranking/relation objectives: target effective ranks were only `4.62/5.10/2.86`, mean cosines `0.285/0.757/0.789`, and Stage3 scores were all below fixed A. The ranking loss with learned per-item radii rewards scale changes that dominate angular separation; no constraint preserves angular diversity. Returning to round-143 behavior, adding an explicit isotropic constraint on the **unit angular directions** while keeping the decoupled bounded radial scalar should preserve angular effrank and target-to-SID transfer, while still allowing radial hierarchy and decreasing relation loss.

Next hypothesis (round 147): **angular isotropic regularization + decoupled bounded radius**. Use v3 unit-normalized direction `u_i`, restore the round-143 isotropic second-moment penalty `D*||U^T U/N - I/D||_F^2` on the valid unit directions `U` (fixed weight 1.0) to prevent angular collapse, add the separate positive bounded per-item radial scalar `r_i = 4*sigmoid(s_i)` initialized at `r_i=1`, and form `z_i = r_i*u_i`. C uses the same parameterization as Euclidean control, B/D use hyperbolic tangent distances, C/D keep scale-free log-ratio relation supervision, and deterministic target generation stays fixed. Test whether angular stability plus radial freedom yields `D > C > B > A` or `D > B > C > A`.

## 8. Artifacts

- Manifest: `results/research/rq3_round146_geometry/manifest.json`
- Verdict: `results/research/rq3_round146_geometry/VERDICT.json`
- Per-group results: `stage3_B_result.json`, `stage3_C_result.json`, `stage3_D_result.json`
