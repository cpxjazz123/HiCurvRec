# Issue #597 verdict — ConformalPTRQ

## Outcome

| gate | hits | Recall@10 | line | delta | result | Stage4 | R2 |
|---|---:|---:|---:|---:|---|---|---|
| A graphwedge | **2,484** | `0.10027450347166156` | 2,481 | **+3** | **PASS** | PASS | `r2:genrec/295/` |
| B graphm3 | **2,303** | `0.09296786694655255` | 2,468 | **−165** | **FAIL** | PASS | `r2:genrec/296/` |

A is `−61` vs `#595`, `−53` vs `#593`, `−126` vs `#579`. B is `+15` vs `#595` but `−42` vs
`#593`, `−63` vs `#579`, `−165` vs the `#488` line.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_7ff08bd90b39403e8bbb6dbab60fe13b` |
| collision | `0.03698851038097162` |
| first failure L1/L2/L3/full | `12,135 / 7,865 / 1,486 / 802` |
| conditional L2\|L1 / L3\|L2 | `0.37762 / 0.68860` |
| curvature | `[-0.32627, 0.61785, 0.65886, 0.64262]` |
| running RMS L1 / L2 | `1.0052/0.9901/0.9899/0.9908` / `1.0057/0.9893/0.9891/0.9900` |
| `hat(lambda)` L1 / L2 range | `0.9416–1.0334` / `0.9120–1.0542` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_c974dce814fb4b608634e75f99c01287` |
| collision | `0.07941947188066922` |
| first failure L1/L2/L3/full | `12,005 / 8,210 / 1,357 / 897` |
| conditional L2\|L1 / L3\|L2 | `0.35694 / 0.70222` |
| curvature | `[0.58884, 0.53939, 0.50574, 0.37285]` |
| running RMS L1 / L2 | `0.9995/0.9996/0.9996/0.9997` / `0.9995/0.9996/0.9995/0.9996` |

## Hypotheses

| id | status | result |
|---|---|---|
| H1 conformal transport fixes the L2 cross-bucket mismatch | **INCONCLUSIVE** | L2 first-failure improves on both branches (`7,865` vs `8,202`; `8,210` vs `9,131`), but A loses 61 hits and B remains 165 below the gate. |
| H2 frozen assignment/decoder remains binding | **SUPPORTED** | Transport changes L2 but B still fails by 165; A is 126 below `#579`. |
| H3 zero curvature / volume normalization is exact | **SUPPORTED** | Zero-curvature forward is Euclidean; per-block `mean(hat(lambda)^2)=1` within 1e-6; eval is batch-size independent. |

## Code evidence
`conformal_pt.py` implements bounded curvature, block lambda, running-RMS normalization and
detached prefix transport. Tests: zero-curvature exact Euclidean, volume conservation and
monotonicity, non-zero encoder/codebook/head/raw-c gradients, eval batch-size independence.
The four-rank smoke asserts bitwise equality of `raw_c`, `running_rms_l1/l2`, all codebooks and
head across ranks.

## Knowledge increment
Transport is implemented and mathematically validated, and it does improve the L2 first-failure
on both motifs, but the composite score is not recovered; the residual bottleneck is still the
frozen assignment/decoder and the A/B trade-off. No retry, seed, ablation or reference retraining.

## Closing checks
1. Production code implemented: yes (two independent trees).
2. Tests executed: yes (49+56 passed, 1 skipped; two DDP smokes).
3. Training completed: yes (two Stage2, two Stage3, Stage4 PASS, R2 archives).
4. Infra boundary: FROZEN; baseline, `tools/`, `assets/`, target generator untouched.
5. Executable work remaining: no.

Evidence: `DIAGNOSIS.md`, `HYPOTHESES.json`, `RUN_LOG.md`, `PROVENANCE.json`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `stage4_audit_a.json`, `stage4_audit_b.json`.
