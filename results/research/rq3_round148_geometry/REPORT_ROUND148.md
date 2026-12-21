# MotifGraphSID Round 148 - Angular Isotropy with Radial Anchor Regularization

## 1. Mechanism and TDD

- Mechanism: retain v3 unit-normalized angular directions `u_i` from `ControlledViewFusion(fuse_normalize=True)` and the angular isotropic second-moment penalty weight `1.0` on valid unit directions `U`; retain the decoupled per-item bounded radial scalar `r_i = 4 * sigmoid(s_i)` initialized at `r_i=1` (`s_i=log(1/3)`) with `z_i = r_i * u_i`; add a fixed radial anchor penalty toward unit radius on valid items: `mean_valid((log r_i)^2)` with fixed weight `1.0`. Invalid rows remain zero.
- B/D use hyperbolic tangent-space distance; C uses identical radial parameterization with Euclidean geometry; C/D retain train-only scale-free log-ratio multigranularity relation supervision (`weight=1.0`, 512 pair samples per class per level, `eps=1e-6`); B has no relation supervision.
- Deterministic target generation: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=42`.
- Candidate trees were copied from `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v3_rq`; only `ARM_NAME`, target binding, bounded positive radial norm validation, and wiring tests changed. Stage2/Stage3 training configuration and hyperparameters were unchanged.
- Mechanism script/tests: `tools/research/rq3_round148_geometry.py`, `tools/research/tests/test_rq3_round148_geometry.py`, `tools/research/rq3_round148_stage2_metrics.py`.
- TDD: red `ImportError: rq3_round148_geometry missing`; green `7 passed in 2.27s`.
- Candidate tree tests: B/C/D each `18 passed` (`26.51s`, `26.51s`, `26.52s`).

## 2. Frozen Targets (training diagnostics)

| Group | Target sha256 | Digest | Test top-10 | Effective rank | Mean cos | Norm min / mean / max | Relation loss | Anchor loss | Wall time (s) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| B | `434478257785106ccfb9bc692ff1b8d9cba2564a2ae2b842ccdf91f992eda1b1` | `3dbfad3db596a0fc23ca0b76598fd72cc847cc0e29ccee6cbe9cd8c7347cf7d9` | 0.06788 | 31.2707 | 0.00265 | 0.779 / 1.278 / 3.910 | — | 1.08e-7 → 0.12404 | 129.02 |
| C | `4442fbe92d4afaae9a26411d520cb16b87bbd097c6f08a4dbf2c9daf59560607` | `14bd5950e51e2401a1c344f3ee53967da2bc2dcb3df1c8b92c631003fb105718` | 0.06662 | 31.1785 | 0.03950 | 0.640 / 1.689 / 3.777 | 1.28980 → 1.23607 | 4.48e-6 → 0.35549 | 77.28 |
| D | `121895ff083441abef783f4a750275261bc4e1cefdcf2f5ffbb0de71e9b7d38a` | `6f8a9ddcb7bd2f811daea3e956c87f647031d5d6a49a471391c0a2d5344c3c4c` | 0.07448 | 29.8561 | 0.00415 | 0.244 / 1.308 / 3.618 | 1.29547 → 1.05009 | 4.04e-6 → 0.18922 | 211.67 |

Radial anchor reduced but did not eliminate radial drift: final anchor losses 0.124/0.355/0.189 and norms still reached 3.6–3.9. D retained the strongest target test top-10 (0.07448).

## 3. A Fixed Baseline (reused, not rerun)

- Arm: `TIGER_2018_motifgraphsid_rq3mg_A_rq`
- Stage2 run_id: `stage2_56d6cc2e81b9478e8c6f2a591f14d5ff`
- SID sha256: `6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c`
- Stage3: R@5 `0.0799693`, R@10 `0.0996286`, NDCG@5 `0.0669396`, NDCG@10 `0.0732017`, full hits `2468`
- Evidence: `results/stage3_T5Train/TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json`; `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json`.

## 4. B-D Stage2 Formal Results (section 63 recorded and committed)

| Group | Arm | Run ID | SID sha256 | L1 Hard ER | L1 pos/neg | L1/L2/L3 distinct | L3 collision | Conditional G3 |
|---|---|---|---:|---|---|---:|---:|---:|
| B | `TIGER_2018_motifgraphsid_r148_B_rq` | `stage2_058ed15c2738430d9d10c5f948451f46` | `92d299269cbd900d017df877dac9c9a2bc098a7945c7b4c5441c7028dfae2881` | 0.9101808 | 0.0898192 / 0.0050621 | 254 / 7682 / 9731 | 0.0192502 | 0.4785204 |
| C | `TIGER_2018_motifgraphsid_r148_C_rq` | `stage2_f5146a62eefa4984b220897981d47d61` | `49f5dba787a8523499684c233ae9a2d04f7bdf851ad2dcb19c43c1b59bc36628` | 0.9229372 | 0.0770628 / 0.0056018 | 231 / 7617 / 9772 | 0.0151179 | 0.5083678 |
| D | `TIGER_2018_motifgraphsid_r148_D_rq` | `stage2_a41c426a115741f085111a9b132c5c3e` | `fdfee55a7bfcb4e109ffcdce9670b3ee653f880216f49bab316fd0e1523cffb9` | 0.9067092 | 0.0932908 / 0.0078299 | 235 / 7150 / 9728 | 0.0195525 | 0.6387191 |

## 5. B-D Stage3 Formal Results and Required Ordering

| Group | test_final | R@5 | R@10 | NDCG@5 | NDCG@10 | Full hits | Result record |
|---|---|---:|---:|---:|---:|---:|---|
| A (fixed) | `.../TIGER_2018_motifgraphsid_rq3mg_A_rq/logs/Amazon_2018_Instruments/Dec-20-2026_22-59-35/test_final.json` | 0.0799693 | **0.0996286** | 0.0669396 | 0.0732017 | 2468 | `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json` |
| B | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r148_B_rq/logs/Amazon_2018_Instruments/Dec-21-2026_10-37-06/test_final.json` | 0.0800904 | **0.0981350** | 0.0680711 | 0.0739022 | 2431 | `results/research/rq3_round148_geometry/stage3_B_result.json` |
| C | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r148_C_rq/logs/Amazon_2018_Instruments/Dec-21-2026_10-57-58/test_final.json` | 0.0787179 | **0.0955111** | 0.0670456 | 0.0724542 | 2366 | `results/research/rq3_round148_geometry/stage3_C_result.json` |
| D | `results/stage3_T5Train/TIGER_2018_motifgraphsid_r148_D_rq/logs/Amazon_2018_Instruments/Dec-21-2026_11-18-40/test_final.json` | 0.0777894 | **0.0968432** | 0.0652716 | 0.0713791 | 2399 | `results/research/rq3_round148_geometry/stage3_D_result.json` |

**Observed descending order: `A > B > D > C`**

`0.0996286 (A) > 0.0981350 (B) > 0.0968432 (D) > 0.0955111 (C)`

- **`D > C > B > A`: NOT satisfied** (A is highest).
- **`D > B > C > A`: NOT satisfied** (A is highest).
- B is only `0.1494pp` below fixed A; D is `0.2785pp` below A; C is `0.4118pp` below A.
- Reference: v3 R@10 `0.1041095`, `beh_rq` `0.103585`, `base_rq` `0.0845`; all B-D are below v3 and beh_rq, above base_rq.

## 6. Stage4 Diagnostics (all vs `TIGER_2018_motifgraphsid_v3_rq`)

All groups have `valid_mask_agreement=1.0`.

| Group | Target effrank | Mean cos | Overlap@10 | Val top-1 Δpp (p; CI) | Val top-5 Δpp (p; CI) | Val top-10 Δpp (p; CI) |
|---|---:|---:|---:|---|---|---|
| B | 31.2707 | 0.00339 | 0.3817 | +0.5984 (p=1.50e-12; [0.4487, 0.7560]) | +1.5202 (p=5.72e-51; [1.3260, 1.7346]) | +1.5970 (p=9.14e-45; [1.3787, 1.8235]) |
| C | 31.1785 | 0.04384 | 0.4218 | -0.9501 (p=1.81e-51; [-1.0876, -0.8207]) | -1.7628 (p=5.54e-86; [-1.9529, -1.5566]) | -1.9366 (p=7.17e-76; [-2.1390, -1.7425]) |
| D | 29.8561 | 0.00518 | 0.3622 | +0.1011 (p=0.171; [-0.0283, 0.2385]) | +1.1078 (p=1.15e-32; [0.9298, 1.3020]) | +1.1401 (p=1.81e-30; [0.9460, 1.3423]) |

- **SID collisions**: B L1 `254 / 0.97440`, L2 `7682 / 0.22576`, L3 `9731 / 0.01925`; C L1 `231 / 0.97672`, L2 `7617 / 0.23231`, L3 `9772 / 0.01512`; D L1 `235 / 0.97632`, L2 `7150 / 0.27938`, L3 `9728 / 0.01955`.
- **Bucket migration vs v3**: B L1 same `0.01270` (changed `9796`), L2/L3 changed `9922`; C L1 same `0.01875` (changed `9736`), L2/L3 changed `9922`; D L1 same `0.00837` (changed `9839`), L2 same `0.00010` (changed `9921`), L3 changed `9922`.
- **Validation SID prefix hit deltas**: B L1 `-10.2212pp (p=4.65e-305)`, L2 `-0.6903pp (p=5.99e-24)`, L3 `-0.1009pp (p=1.70e-4)`; C L1 `-11.4969pp`, L2 `-0.2866pp (p=0.00309)`, L3 `-0.6984pp (p=9.38e-32)`; D L1 `-9.8741pp (p=3.81e-282)`, L2 `+0.5086pp (p=6.62e-7)`, L3 `-0.1211pp (p=0.0232)`.
- Stage4 roots:
  - B: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r148_B_rq/TIGER_2018_motifgraphsid_v3_rq/434478257785_5ac79efa7647/`
  - C: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r148_C_rq/TIGER_2018_motifgraphsid_v3_rq/4442fbe92d4a_5ac79efa7647/`
  - D: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_r148_D_rq/TIGER_2018_motifgraphsid_v3_rq/121895ff0834_5ac79efa7647/`

## 7. Failure Diagnosis and Next Hypothesis

- Radial anchoring recovered B relative to Round 147 (`0.09321 -> 0.098135`, full hits `2309 -> 2431`) and kept B/D validation paired positive vs v3 (+1.60pp / +1.14pp top-10). However anchor weight 1.0 did not prevent ranking loss from moving radii away from 1 (final anchor losses B/C/D `0.124/0.355/0.189`, norm max `3.62–3.91`), so B did not recover Round 143's unit-norm angular-isotropic target quality (`0.1020`). C fell to `0.09551` while D remained `0.09684`; D's Stage3 L3 conditional accuracy was lower than B's (`86.4%` vs `90.9%`), so D full hits trailed B despite stronger Stage2 L1 ER and G3.
- Next hypothesis: **relation-only radial parameter with stop-gradient to ranking**. Retain Round 143 unit directions `u_i` and angular isotropic penalty weight 1.0; introduce radial scalar `s_i` whose gradient comes only from the multigranularity relation loss, while next-item ranking/candidate logits use `r_i = 4*sigmoid(s_i)` with `s_i.detach()` (i.e., ranking gradients cannot move radii). B has no relation loss, so its radii stay exactly 1 and recover Round 143 B target quality (`0.1020`); C/D learn relation-driven radial hierarchy without ranking interference; Euclidean C uses the same parameterization; D hyperbolic ranking uses the relation-driven radii. Aim for `D > C > B > A` or `D > B > C > A` on formal Stage3 test R@10.

## 8. Reproducibility and Status

- Mechanism TDD: red `ImportError`, green `7 passed in 2.27s`.
- Candidate tree tests: B/C/D each `18 passed`.
- Stage2 runs: 4-card, 1000 epochs, seed 42 (B/C/D all completed).
- Stage3 runs: 150 epochs, beam 20, deterministic, `COUNT_ONLY=True` (B/C/D all completed).
- Record/verdict: `results/research/rq3_round148_geometry/manifest.json`, `VERDICT.json`.
- Per-group results: `stage3_B_result.json`, `stage3_C_result.json`, `stage3_D_result.json`.
