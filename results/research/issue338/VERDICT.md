# Issue #338 — VERDICT

## The #337 reproduction (C1)

| metric | #337 | this run | verdict |
|---|---|---|---|
| positive pairs | 24,772 | 24,772 | same |
| L1 ΔP (valid pairs) | +0.06128 | **+0.0612789** | exact |
| new shared / lost shared | 2,212 / 694 | **2,212 / 694** | exact |
| holdout behavior-edge ΔP | +0.03810 | **+0.0380981** | exact (the #337 RNG consumption order reconstructed) |

The training-exposed (fit) edges stay separate; the holdout's 23,072 edges are the independent
generalization口径.

## The topology labels (C2; the frozen directed graph `assets/behavior_graph_2018`)

The multi-label coverage: the direct same-direction 3,409, the direct reverse 3,329 (any direct
4,413); the common predecessor 11,814; the common successor 11,445; the directed 2-hop 14,294; the
triangle (the endpoints with a common neighbour) 16,444; the closed (the direct edge + the common
neighbour) 4,274. The disjoint signature precedence (frozen before the analysis):
**closed_triangle > open_direct_edge > open_two_hop_chain > open_common_predecessor >
open_common_successor > none**. The holdout edges are not back-filled into the graph.

## The disjoint reconciliation (C3; the additivity verified: the net 841+18+321+66+33+239 = 1,518 = the total net; the contributions sum to +0.06128)

| signature | pairs | both | only dcb | only base | neither | net | within lift | contribution [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| closed_triangle | 4,274 | — | — | — | — | 841 | **0.1968** | **0.03395 [0.1827, 0.2110]** |
| open_direct_edge | 139 | — | — | — | — | 18 | 0.1295 | 0.00073 [0.0360, 0.2230] |
| open_two_hop_chain | 10,110 | — | — | — | — | 321 | 0.0318 | 0.01296 [0.0258, 0.0376] |
| open_common_predecessor | 1,248 | — | — | — | — | 66 | 0.0529 | 0.00266 [0.0353, 0.0697] |
| open_common_successor | 812 | — | — | — | — | 33 | 0.0406 | 0.00133 [0.0185, 0.0640] |
| none | 8,189 | — | — | — | — | 239 | 0.0292 | 0.00965 [0.0232, 0.0358] |

(The per-class both/only-dcb/only-base/neither counts are in `ANALYSIS_338.json`.)

* The **closed triangles dominate**: 0.0340 of the +0.0613 (55 %) — the largest contribution and the
  strongest within-class lift (19.7 pp; the not-closed baseline 2.9 pp, a 6.7× enrichment).
* The **open two-hop chains** contribute 0.0130 (21 %) mainly by **volume** (10,110 pairs, the lift
  3.2 pp ≈ the baseline).
* The **none** class contributes 0.0097 (16 %) with the baseline lift 2.9 pp — the global shift.
* The common predecessor/successor classes are small but enriched (5.3/4.1 pp; 1.8×/1.4×).

## The stratification (C4; the frozen rules)

The co-occurrence intensity: the 0 cooc 20,359 pairs Δ +0.0324; the 1 cooc 341 Δ +0.0997; the 2+
cooc 4,072 **Δ +0.2026** — the repeated-co-occurrence pairs carry the strongest lift. The anchor
degree: the low 2,933 Δ +0.0515; the mid 3,325 +0.0653; the high 18,514 +0.0621 (the similar).
The holdout behavior edges by the signature: the closed 14,710 (the lift 3.88 pp; the contribution
0.02475) vs the open direct 8,362 (3.68 pp; 0.01335) — **the closed structure's advantage persists
on the held-out edges, weakly**.

## Conclusion (C5)

* The dcb's L1 sharing gains concentrate in the **closed-triangle topology** (the behavior edges
  with a common neighbour): the strongest within-class lift and the largest contribution; the
  two-hop chains add mostly volume; the global baseline accounts for the rest.
* The enrichment is relative to the base-rate (the none class): the closed +6.7×, the direct +4.4×,
  the common pred/succ +1.8×/+1.4×.
* On the independent holdout edges the closed structure's lift persists (3.88 pp vs 3.68 pp for the
  open direct) — the direction reproduces, the magnitude is weaker.
* This is a **topology attribution of the archived-group difference**, not a single-mechanism causal
  claim and not a recall gain: the Stage3 Recall@10 stays background.

## Limits

The archived groups (not a single-variable control); the directed graph is the 2018 training graph
(the holdout/test edges excluded); the signature precedence is one frozen choice (the multi-label
coverage is reported alongside); the anchor bootstrap treats the rows as the units.

Artifacts: `ANALYSIS_338.json`, `analysis_338.py`, `RUN_LOG.md`.
