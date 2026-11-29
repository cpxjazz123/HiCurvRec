# Issue #291 — VERDICT

## Mechanism under test

Keep every native `(seen_history[-1] -> target)` positive; multiply its loss contribution in the
frozen r48k2-family behaviour contrast by a fixed curvature weight:
`w = 0.75 + 0.5 · percentile(curvature | matched cell)` over
cell = (undirected-degree quartile, min(common neighbours, 3), directed pattern); direction HIGHER
from the in-training held-out study; fallback 1 when the section is undefined; the defined weights
normalised to batch-mean 1 at train time. Nothing else changes: the positives, the negatives, the
sampling order, the distance (Euclidean contrast, `GEOMETRY_OFF=True`), the temperature, the
behaviour-weight ramp, the gradient routing, the model and the codebooks.

**Owner-directed scope change (2026-11-29)**: the experiment runs on the **2018 dataset with the
1000-epoch contract** instead of the 2023/3000-epoch r48k2 recipe. Consequence: the #290 absolute
gate (P > 0.13294103309598007, N < 0.008601498927791409, C < 0.0712978403221215) is a
2023-population quantity and is **NOT_APPLICABLE** on the 2018 population; the paired comparison
(C7–C9) is the acceptance.

## Root cause targeted and the causal path

* The r48k2-family positives are exchangeable samples of the behaviour stream; the #290 study shows
  sectional curvature ranks persisted transitions above matched non-persisted ones — reproduced on
  the 2018 graph below.
* The reweighting moves the contrastive's attraction budget toward the pairs the curvature says are
  more likely to be true associates, without deleting any native positive.
* Falsifiable prediction: ΔP (candidate − control) > 0 with a 95 % paired-bootstrap lower bound > 0,
  N and C not worse.

## Direction evidence on the 2018 graph (in-training held-out)

| estimator | AUC | 95 % CI | direction |
|---|---|---|---|
| BFS sectional proxy (the study estimator, used for the weights) | **0.6962** | [0.6828, 0.7093] | HIGHER |
| per-item kappa table proxy `sqrt(κiκj)` | 0.4964 | [0.4800, 0.5117] | none (CI contains 0.5) |

`STUDY_2018_BFS.json` (strong/weak 2,385/2,385, 17 cells) and `STUDY_2018.json`. The per-item κ
table is flat (0.89–1.07) and carries no directional signal; the weights therefore use the BFS
estimator — the same measurement family as the #290 study.

## Weight table (2018)

`weights_2018.npz` + `WEIGHTS_2018.json`: 115,364 undirected native pairs; **73,447 defined
(63.7 %)**; 35 matched cells; w ∈ [0.7500, 1.25], mean 1.0; direction HIGHER (AUC 0.6962).
Real 2,048-pair batch: 68.3 % defined / 31.7 % fallback (`C1_readout_2018.json`).

## Acceptance table

| id | requirement | evidence | verdict |
|---|---|---|---|
| C1 | real code path, config/shapes/fallback/gradients/encoder | `C1_readout_2018.json`: EPOCHS=1000, batch 4096, ratio 0.0, GEOMETRY_OFF=True; residual `[3, 4096, 32]`; encoder grad 0.286, codebooks None; encoder step 0.706 (recon) vs 0.533 (with behaviour) | **PASS** |
| C2 | unit weights recover the control | real-batch identity: control 7.61322784 vs unit 7.61322784, abs diff **0.0** | **PASS** |
| C3 | directed swap: gradient responds, pool unchanged | real batch Δ 3.8e-6; synthetic fixed batch Δ large; inputs byte-identical (`tests/test_identity_intervention.py` 4/4) | **PASS** |
| C4 | checkpoint reload: weight distribution, coverage, degradation | `C4_C6_audit_2018.json`: two weight quantile sets; 63.7 % coverage; no NaN/degenerate weights; SID collision 0.0430 (control 0.0464) | **PASS** |
| C5 | recheck the intervention and unit-weight ablation on the final checkpoint | reloaded checkpoint: identity abs diff **9.5e-7**, intervention response 1.19e-5 | **PASS** |
| C6 | SID exported from the same checkpoint + hash | `item_sids.json` sha `1b38dd9bd2a791392dfc8f933ee32022eecc0652ad537bd97cfa6073cfc964a8`; checkpoint sha `78b73afe2060b15b…` | **PASS** |
| C7 | paired #277 P/N/C + CI on the frozen population | `EVAL_291_2018.json`: control P 0.153439 / N 0.007450 / C 0.046362; candidate P 0.144639 / N 0.006436 / C 0.043036; 24,772 rows; bootstrap 2000 | **PASS** |
| C8 | ΔP 95 % lower bound > 0 | ΔP = **−0.008800**, CI [−0.011828, −0.005852] | **FAIL** |
| C9 | ΔN ≤ 0 and ΔC ≤ 0 | ΔN = −0.001014, ΔC = −0.003326 | **PASS** |
| C10 | the #290 absolute gate | `NOT_APPLICABLE` — 2023-population thresholds, owner-directed 2018 scope | **N/A** |
| C11 | evidence files | this directory (`RUN_LOG.md`, `STUDY_2018*.json`, `WEIGHTS_2018.json`, `weights_2018.npz`, `C1_readout_2018.json`, `C4_C6_audit_2018.json`, `EVAL_291_2018.json`, tests, patch scripts) | **PASS** |
| C12 | comparable evaluation → close | comparable (same tree, seed, data order, budget; frozen evaluator/population; instrument sanity: the frozen r48k2 SID reproduces #290's P/N/C exactly) | **CLOSE** |

## Implementation / activation / downstream conclusions

* **Implementation**: `TIGER_2018_kwt_rq` is `baseline/TIGER_2018_beh_rq` plus exactly one
  mechanism change (the weight multiplier and its packed lookup). The unit-weight path is bitwise
  identical to the control on the real batch.
* **Activation**: 68.3 % of the real pair batch carries a defined curvature weight; the defined
  weights are normalised to batch-mean 1; the gradient still reaches only the encoder.
* **Downstream**: the reweighting **reduces** the primary metric P by 0.0088 (a 5.7 % relative drop,
  95 % CI entirely below zero) while improving N (−0.0010) and C (−0.0033). The mechanism trades
  L1 positive sharing for a sharper negative/collision partition.

## Knowledge increment

* The 2018 graph's curvature **does** predict persistence (AUC 0.696, the same magnitude as the 2023
  graph), yet **weighting the native positives by it is harmful to P** on the 2018 contract. The
  signal describes which transitions persist, not which pairs should share an L1 prefix; reallocating
  the contrastive budget by it pulls the encoder away from the L1-coherent structure that P measures.
* The per-item κ table is an unreliable proxy for the BFS sectional measurement on 2018 (AUC 0.496
  vs 0.696) — future curvature-supervision experiments must name the estimator, not "curvature".
* Consistent with #290: the P ceiling is governed by the partition (Sinkhorn + data order + the SID
  structure), not by the emphasis among native positives.

## Reproduction

```
python3.9 results/research/issue291/study_2018_bfs.py          # direction evidence (AUC 0.6962)
python3.9 results/research/issue291/build_weights_2018.py      # weights_2018.npz
python3.9 results/research/issue291/patch_k291_2018.py         # candidate tree from the 2018 baseline
python3.9 results/research/issue291/tests/test_*.py            # identity 4/4, known 4/4, mutations 5/5
stage2_start TIGER_2018_kwt_rq                                  # 1000 epochs, SID 1b38dd9b…
python3.9 results/research/issue291/audit_2018.py <sid> <ckpt>  # C4-C6
python3.10 results/research/issue291/eval291_2018.py <control_sid> <candidate_sid>  # C7-C10
```
