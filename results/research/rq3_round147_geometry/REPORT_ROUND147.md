# MotifGraphSID Round 147 - Angular Isotropy Regularization with Decoupled Bounded Radial Targets

## 1. Mechanism and TDD

- Mechanism: retain v3 unit-normalized angular directions `u_i` from `ControlledViewFusion(fuse_normalize=True)` and enable the global angular isotropic second-moment penalty on valid unit directions with fixed weight `1.0`: `ISOTROPY_WEIGHT=1.0`.
- Keep the decoupled per-item bounded radial scalar: `r_i = 4 * sigmoid(s_i)` with `RADIAL_INIT_RADIUS=1.0` (`s_init=log(1/3)`), `z_i = r_i * u_i`; invalid item rows remain zero. B/D use hyperbolic tangent-space distance; C uses the same radial parameterization with Euclidean geometry; C/D retain train-split scale-free log-ratio multigranularity relation supervision (`weight=1.0`, 512 pair samples per class per level, `eps=1e-6`); B has no relation supervision.
- Target generation was deterministic: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=42`.
- Candidate trees were copied from `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v3_rq`; only `ARM_NAME`, target binding, bounded positive radial norm validation, and wiring tests changed. Stage2/Stage3 training configuration and hyperparameters were unchanged.
- Mechanism script/tests: `tools/research/rq3_round147_geometry.py`, `tools/research/tests/test_rq3_round147_geometry.py`, `tools/research/rq3_round147_stage2_metrics.py`.
- TDD: red `ImportError: rq3_round147_geometry missing`; green `5 passed in 6.89s`.
- Candidate tree tests: B/C/D each `18 passed` (`60.12s`, `60.12s`, `60.13s`).

## 2. Frozen Targets (training diagnostics)

| Group | Target sha256 | Digest | Test top-10 | Effective rank | Mean cos | Norm min / mean / max | Relation loss | Wall time (s) |
|---|---|---|---:|---:|---:|---|---:|---:|
| B | `9400fc632b0d91ea4863f68393fedbe7c4fd8790cae00247379ed2bcf17b0f35` | `d792f818fad142b5dd5f99c39a456614065dc76d1aa1230edacb989c24f9c5e7` | 0.06739 | 31.3405 | 0.00349 | 0.1146 / 1.7817 / 3.9228 | — | 121.54 |
| C | `d4850c76fe3945a7a3e9605bbdb7f2ea01c065545fadad5dc5d2b88a8c95073e` | `52f0ada69277eb238c88df827ebf9ea9027b68ecfa9711bbbc99b39b7dd0a6fa` | 0.06646 | 31.3746 | 0.03837 | 0.2022 / 2.2691 / 3.7982 | 1.28980 → 1.21971 | 59.60 |
| D | `a01deab661effc832c9ed18428f8632994de1bb2f0f55678fa71cedc7582ca97` | `e652987ea973c27e4f8271b9db5d3b770cbfa1d6853493d9cc7f36d3bce65d33` | 0.07225 | 30.2280 | 0.00449 | 0.0219 / 1.6919 / 3.7444 | 1.29547 → 0.95615 | 212.36 |

Angular isotropy prevented direction collapse relative to Round 146; D retained free radial diversity and the strongest target test top-10 among B–D.

## 3. A Fixed Baseline (reused, not rerun)

- Arm: `TIGER_2018_motifgraphsid_rq3mg_A_rq`
- Stage2 run_id: `stage2_56d6cc2e81b9478e8c6f2a591f14d5ff`
- SID sha256: `6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c`
- Stage3: R@5 `0.0799693`, R@10 `0.0996286`, NDCG@5 `0.0669396`, NDCG@10 `0.0732017`, full hits `2468`
- Evidence: `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json`; `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json`.

## 4. B-D Stage2 Formal Results (section 63 recorded and committed)

| Group | Arm | Run ID | SID sha256 | L1 Hard ER | L1 pos/neg | L1/L2/L3 distinct | L3 collision | Conditional G3 |
|---|---|---|---:|---|---|---:|---:|---:|
| B | `TIGER_2018_motifgraphsid_r147_B_rq` | `stage2_0f4fddf533364f8c94dda6c031b20e2e` | `268923db9d77cdf203258f53a6eacc910d4c192fcfd94807caad92fe9965130c` | 0.9401744 | 0.0598256 / 0.0058815 | 244 / 7618 / 9770 | 0.0153195 | 0.5124839 |
| C | `TIGER_2018_motifgraphsid_r147_C_rq` | `stage2_d14c7bb392ac43fba9a8df23af1ec7db` | `c7463a646f77f40bdfb45cf64859d44f58152bbd06f1553c896e308a053b84e7` | 0.9222509 | 0.0777491 / 0.0068358 | 213 / 7668 / 9786 | 0.0137069 | 0.4946539 |
| D | `TIGER_2018_motifgraphsid_r147_D_rq` | `stage2_2578d0d7cdac40dda7755eea6c532186` | `8b8e3bc7cad1a02ba863cf06e452be0d8665147d92482a01262b6093ae252dc9` | 0.9209995 | 0.0790005 / 0.0088365 | 232 / 7159 / 9727 | 0.0196533 | 0.6457897 |

## 5. B-D Stage3 Formal Results and Required Ordering

| Group | test_final | R@5 | R@10 | NDCG@5 | NDCG@10 | Full hits | Result record |
|---|---|---:|---:|---:|---:|---:|---|
| A (fixed) | `.../TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json` | 0.0799693 | **0.0996286** | 0.0669396 | 0.0732017 | 2468 | `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json` |
| B | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r147_B_rq/logs/Amazon_2018_Instruments/Dec-21-2026_09-08-02/test_final.json` | 0.0758518 | **0.0932101** | 0.0644003 | 0.0699893 | 2309 | `results/research/rq3_round147_geometry/stage3_B_result.json` |
| C | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r147_C_rq/logs/Amazon_2018_Instruments/Dec-21-2026_09-30-02/test_final.json` | 0.0791216 | **0.0965606** | 0.0673803 | 0.0729752 | 2392 | `results/research/rq3_round147_geometry/stage3_C_result.json` |
| D | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r147_D_rq/logs/Amazon_2018_Instruments/Dec-21-2026_09-51-28/test_final.json` | 0.0781931 | **0.0970047** | 0.0662059 | 0.0722676 | 2403 | `results/research/rq3_round147_geometry/stage3_D_result.json` |

**Observed descending order: `A > D > C > B`**

`0.0996286 (A) > 0.0970047 (D) > 0.0965606 (C) > 0.0932101 (B)`

- **`D > C > B > A`: NOT satisfied** (A is highest).
- **`D > B > C > A`: NOT satisfied** (A is highest).
- Required internal order among new groups does hold: `D > C > B`.
- Reference: v3 R@10 `0.1041095`, `beh_rq` `0.103585`, `base_rq` `0.0845`; all B–D are below v3 and beh_rq, above base_rq.

## 6. Stage4 Diagnostics (all vs `TIGER_2018_motifgraphsid_v3_rq`)

All groups have `valid_mask_agreement=1.0`.

| Group | Target effrank | Mean cos | Overlap@10 | Val top-1 Δpp (p; CI) | Val top-5 Δpp (p; CI) | Val top-10 Δpp (p; CI) |
|---|---:|---:|---:|---|---|---|
| B | 31.3405 | 0.00445 | 0.3778 | +0.4326 (p=9.42e-8; [0.2911, 0.5903]) | +1.3463 (p=2.50e-43; [1.1603, 1.5404]) | +1.2089 (p=1.02e-28; [1.0067, 1.4191]) |
| C | 31.3746 | 0.04300 | 0.4266 | -0.9339 (p=6.05e-49; [-1.0675, -0.8046]) | -1.7466 (p=2.12e-83; [-1.9528, -1.5443]) | -1.9083 (p=7.28e-74; [-2.1146, -1.7102]) |
| D | 30.2280 | 0.00444 | 0.3602 | -0.0526 (p=0.461; [-0.1780, 0.0728]) | +0.9865 (p=1.68e-27; [0.8086, 1.1807]) | +0.8571 (p=1.15e-17; [0.6711, 1.0594]) |

- **SID collisions**: B L1 `244 / 0.97541`, L2 `7618 / 0.23221`, L3 `9770 / 0.01532`; C L1 `213 / 0.97853`, L2 `7668 / 0.22717`, L3 `9786 / 0.01371`; D L1 `232 / 0.97662`, L2 `7159 / 0.27847`, L3 `9727 / 0.01965`.
- **Bucket migration vs v3**: B L1 same `0.00101` (changed `9912`), L2/L3 changed `9922`; C L1 same `0.01068` (changed `9816`), L2/L3 changed `9922`; D L1 same `0.00403` (changed `9882`), L2/L3 changed `9922`.
- **Validation SID prefix hit deltas**: B L1 `-13.2206pp (p=0)`, L2 `-0.8437pp (p=4.87e-39)`, L3 `-0.3916pp (p=1.18e-21)`; C L1 `-11.4282pp`, L2 `-0.9244pp (p=1.88e-31)`, L3 `-0.4118pp (p=5.42e-26)`; D L1 `-11.3031pp`, L2 `+0.2099pp (p=0.0317)`, L3 `-0.1373pp (p=1.16e-6)`.
- Stage4 roots:
  - B: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r147_B_rq/TIGER_2018_motifgraphsid_v3_rq/9400fc632b0d_5ac79efa7647/`
  - C: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r147_C_rq/TIGER_2018_motifgraphsid_v3_rq/d4850c76fe39_5ac79efa7647/`
  - D: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r147_D_rq/TIGER_2018_motifgraphsid_v3_rq/a01deab661ef_5ac79efa7647/`

## 7. Failure Diagnosis and Next Hypothesis

- Angular isotropy solved the Round 146 degeneracy: target effrank recovered from `2.86–5.10` to `30.23–31.37`, mean cos dropped to `0.0044–0.0430`, overlap@10 rose to `0.36–0.43`, and the internal order among new groups became `D > C > B` (D highest at `0.0970047`, only `0.2624pp` below fixed A).
- Remaining gap is against fixed A: A's coarse L1 prefix sharing is much stronger (A L1 distinct `49`, L1 Hard ER `0.7997`, L3 collision `0.0475`) whereas B–D disperse into `213–244` L1 codes and show large negative validation L1 prefix deltas (`-11.3` to `-13.2pp`). Full radial freedom improves D relative to B/C but reduces B/C ranking quality relative to Round 143's unit-norm angular-isotropic targets (Round 143 B target test top-10 `0.07833`, Stage3 R@10 `0.1020`; Round 147 B target test top-10 `0.06739`, Stage3 R@10 `0.09321`).
- Next hypothesis: add a **radial anchor regularization** toward unit radius on top of angular isotropy and decoupled bounded radius, so radial deviations are admitted only when driven by the multigranularity relation signal; B/C should recover unit-norm quality (Round 143-like) while D keeps relation-driven radial structure, aiming for `D > C > B > A` or `D > B > C > A`.

## 8. Reproducibility and Status

- Mechanism TDD: red `ImportError`, green `5 passed in 6.89s`.
- Candidate tree tests: B/C/D each `18 passed`.
- Stage2 runs: 4-card, 1000 epochs, seed 42 (B/C/D all completed).
- Stage3 runs: 150 epochs, beam 20, deterministic, `COUNT_ONLY=True` (B/C/D all completed).
- Record/verdict: `results/research/rq3_round147_geometry/manifest.json`, `VERDICT.json`.
- Per-group results: `stage3_B_result.json`, `stage3_C_result.json`, `stage3_D_result.json`.
