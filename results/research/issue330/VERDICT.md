# Issue #330 — VERDICT

## Mechanism (one change)

The #304 frozen protocol (difficulty strata, pool, anchors, positive budget K=4, extra negatives,
loss, config) with the **co-occurrence-weighted graph distances** in the curvature signal: the edge
length `1/(1+log1p(cooc))` scaled so the training graph's median length is 1, the weighted shortest
paths (Dijkstra) replacing the BFS hop distances in the #291 sectional proxy. The unweighted S2 is
the main control; S1 (co-occurrence) the incremental reference. Everything else is bit-identical.

## Pre-training verification

* Equal-edge restoration: with all lengths=1 the weighted dijkstra reproduces the unweighted BFS
  distances exactly (max abs diff 0.0 over 98,267,578 pairs).
* The intervention: 925/39,540 slots (2.3 %) change vs S2; anchors and negatives identical.
* Smoke: the real entry one-epoch run passes (collision 0.036384); behaviour graph N/A.
* SID gate: collision 0.045958 < 0.40; quant_error 0.038, effective rank 6.13.

## Stage2 (1000 epochs, frozen 2018 protocol)

* SID layer record: L1 hard ER 0.855208, distinct L2 6,788, distinct L3 9,466, L3 collision
  0.045958, refinement gain 0.800448 bits.
* #277 P/N/C (valid, same evaluator): candidate 0.151784 / 0.006882 / 0.045958; S2 0.156104 /
  0.007397 / 0.045757; S1 0.151744 / 0.007392 / 0.048277. **The Stage2 P/N/C does not predict the
  Stage3 gain** (the candidate's P is lower than S2's, yet its Stage3 recall is much higher) — the
  issue's own caution is confirmed.

## Stage3 (frozen protocol, n = 24,772, same test users)

| arm | test_R@10 | test_ndcg@10 |
|---|---|---|
| **candidate brW (weighted)** | **0.089496** | 0.067190 |
| S2 (unweighted curvature) | 0.077749 | 0.058899 |
| S1 (co-occurrence) | 0.075610 | 0.057069 |

Paired bootstrap (2,000 draws, seed 42):

| comparison | Δ recall@10 | 95 % CI | Holm p |
|---|---|---|---|
| brW vs S2 | **+0.011747** | **[+0.008679, +0.014736]** | 0.0 |
| brW vs S1 | **+0.013887** | **[+0.010898, +0.016955]** | 0.0 |

**Acceptance: PASS on both confirmatory comparisons** — the 95 % CI lower bound is above zero vs
the unweighted curvature (the edge-length benefit supported) and vs the co-occurrence arm (a gain
beyond co-occurrence).

## Layer decomposition (from the archived prediction beams)

| metric | brW | S2 |
|---|---|---|
| L1 in beam | **0.2471** | 0.2174 |
| L2 given L1 | 0.4397 | 0.4321 |
| L3 given L2 | 0.8377 | 0.8436 |
| full SID in beam | 0.0910 | 0.0792 |
| item top-10 | 0.0895 | 0.0777 |
| mean L1 rank | 2.079 | 2.083 |
| first drop at L1 | 0.7529 | 0.7826 |

The gain is primarily **the correct L1 entering the beam** (+2.97 pp), with the conditional L2/L3
survival roughly unchanged; the mean L1 rank is unchanged.

## Status

PASS (both pre-registered comparisons). Stage3 result archived to `r2:genrec/124/` (40 files,
decode trace rank_mismatches = 0). The mechanism is a single distance-scale change on top of the
frozen #304 protocol; the effect (+0.0117 over S2, +0.0139 over S1) is statistically significant
under the frozen paired test.

## Limits

One change, one 1000-epoch run, one seed (the frozen policy); the weighted table reuses the #291
sectional proxy (a proxy, not the paper's curvature); the intervention is small (925 slots) but
measurable; the layer decomposition uses the beam's SID codes, not teacher-forced scores.

Artifacts: `WEIGHTS_330.json`, `TABLES_330.json`, `VERIFY_330.json`, `EVAL_330.json`,
`LAYERS_330.json`, `PNC_330.json`, `RESULTS_*.json`, scripts `build_weights_330.py`,
`build_tables330.py`, `verify_330.py`, `analysis_330.py`, `layers_330.py`.
