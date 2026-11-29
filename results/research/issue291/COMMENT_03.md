## #291 — final result on the owner-directed 2018 / 1000-epoch contract: C8 FAIL, C9 PASS

**Scope change (owner instruction, 2026-11-29)**: the experiment runs on the 2018 dataset with the
1000-epoch contract (Euclidean behaviour contrast, the iteration baseline `TIGER_2018_beh_rq`) instead
of the 2023/3000-epoch r48k2 recipe; the #290 absolute gate is a 2023-population quantity and is
marked NOT_APPLICABLE on the 2018 population. The paired comparison is the acceptance.

**Direction evidence on the 2018 graph** (in-training held-out, 2,385 strong / 2,385 weak, 17 cells):
BFS sectional estimator **AUC 0.6962 [0.6828, 0.7093], HIGHER**; the per-item κ proxy 0.4964
[0.4800, 0.5117] (no signal) — the weights use the BFS estimator. Weight table: 115,364 native pairs,
**73,447 defined (63.7 %)**, 35 cells, w ∈ [0.75, 1.25].

**Pre-training evidence (C1–C3)**: real-batch unit-weight identity **0.0** (control 7.61322784 vs
candidate 7.61322784); directed swap response 3.8e-6 (synthetic 5.2e-1); encoder gradient 0.286 with
codebooks None; encoder step 0.706 (recon) vs 0.533 (with behaviour). Tests: identity 4/4, hand
answers 4/4, mutations 5/5, weight reference 4/4.

**Post-training audit (C4–C6)**: checkpoint `78b73afe…`, SID `1b38dd9bd2a79139…`, reload identity
9.5e-7, reload intervention 1.19e-5, collision 0.0430.

**Paired evaluation (C7–C9)** — #277 evaluator, 2018 population sha of `valid.parquet`
(24,772 rows, catalogue 9,922); bootstrap 2,000:

| arm | P | N | C |
|---|---|---|---|
| control (all weights 1, `beh_rq`) | **0.153439** | 0.007450 | 0.046362 |
| candidate (curvature weights) | 0.144639 | 0.006436 | 0.043036 |
| **Δ (candidate − control)** | **−0.008800** CI [−0.011828, −0.005852] | −0.001014 | −0.003326 |

* **C8 (ΔP 95 % lower bound > 0): FAIL.**
* **C9 (ΔN ≤ 0, ΔC ≤ 0): PASS.**
* C10: NOT_APPLICABLE (2023 thresholds; owner-directed 2018 scope).

**Verdict.** The curvature reweighting of native positives **trades L1 positive sharing for a sharper
negative/collision partition**: P drops 5.7 % relative (CI entirely below zero) while N and C improve.
The 2018 curvature does predict persistence (AUC 0.696), but weighting the contrastive budget by it
pulls the encoder away from the L1-coherent structure P measures. This is a valid negative
experimental result under the frozen protocol: implementation and activation are proven (C1–C6),
and the failure is scientific, not mechanical.

Evidence (all committed): `results/research/issue291/{VERDICT.md, RUN_LOG.md, STUDY_2018.json,
STUDY_2018_BFS.json, WEIGHTS_2018.json, weights_2018.npz, C1_readout_2018.json,
C4_C6_audit_2018.json, EVAL_291_2018.json, tests/, patch_k291_2018.py}`; candidate tree
`TIGER_2018_kwt_rq`; control SID `a4aae887…`; candidate SID `1b38dd9b…`.
