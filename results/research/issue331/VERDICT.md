# Issue #331 — VERDICT

## Question

Does the #330 weighted-distance curvature-sampling gain (test_R@10 0.089496 vs S2 0.077749,
Δ +0.011747) and its L1-beam advantage (L1-in-beam 0.2471 vs 0.2174) reproduce under a different
Stage2 seed with the frozen tables, anchors, negatives, fallback, losses, model, Sinkhorn costs and
the frozen 2018 Stage3 protocol?

## Design

Pre-registered seed 43 (same for all three arms); the only variable remains the graph edge length
(weighted shortest paths vs BFS hops vs co-occurrence). Trees: TIGER_2018_brW43_rq / brS243_rq /
brS143_rq (only SEED/ARM_NAME/ARM_VARIANT differ from #330's brW/brS2/brS1; the tables/anchors/
negatives are byte-identical). Each Stage2: 1000 epochs, full 2018 protocol, smoke + entry checks
passed. Stage3: frozen 150-epoch protocol, same test users (n = 24,772), same decoding config.

## Stage2 (seed 43)

| arm | L3 collision | L1 hard ER | distinct L2 / L3 |
|---|---|---|---|
| brW43 | 0.043640 | 0.853410 | 6,940 / 9,489 |
| brS243 | 0.053215 | 0.850641 | 6,723 / 9,392 |
| brS143 | 0.055432 | 0.849041 | 6,290 / 9,373 |

P/N/C (valid, same evaluator): brW43 0.152713/0.007010/0.043640; brS243 0.155498/0.007405/0.053417;
brS143 0.156951/0.008241/0.055332. As at seed 42, the weighted arm's Stage2 P is the lowest
(0.1527 vs 0.1555/0.1570) yet its Stage3 recall is highest — the Stage2 P/N/C does not predict the
Stage3 outcome in either seed.

## Stage3 results (paired, same test users)

| arm | test_R@10 | test_ndcg@10 |
|---|---|---|
| brW43 (weighted) | 0.077507 | 0.058157 |
| brS243 (unweighted curvature) | 0.077063 | 0.058422 |
| brS143 (co-occurrence) | 0.076659 | 0.058510 |

| comparison | seed 43 Δ | 95 % CI | Holm p | seed 42 Δ (from #330) |
|---|---|---|---|---|
| weighted vs unweighted | **+0.000444** | [−0.002422, +0.003472] | 0.399 | +0.011747 [+0.008679, +0.014736] |
| weighted vs co-occurrence | **+0.000848** | [−0.001939, +0.003634] | 0.551 | +0.013887 [+0.010898, +0.016955] |

**Neither seed-43 comparison passes the pre-registered criterion (95 % CI lower bound > 0); the
Holm-adjusted p values are 0.399 and 0.551.**

## Layers (seed 43 vs seed 42)

| metric | brW43 | brS243 | seed-42 brW | seed-42 S2 |
|---|---|---|---|---|
| L1 in beam | 0.2196 | 0.2218 | 0.2471 | 0.2174 |
| L2 given L1 | 0.4275 | 0.4255 | 0.4397 | 0.4321 |
| L3 given L2 | 0.8401 | 0.8375 | 0.8377 | 0.8436 |
| full SID | 0.0789 | 0.0790 | 0.0910 | 0.0792 |
| mean L1 rank | 2.147 | 2.080 | 2.079 | 2.083 |

The seed-42 L1-beam advantage (+2.97 pp) **does not reproduce** at seed 43 (−0.22 pp); the seed-42
full-SID advantage (+1.18 pp) also does not reproduce (−0.01 pp).

## Conclusion

At seed 43 the weighted-distance effect is +0.0004 over the unweighted curvature (CI crosses zero)
and +0.0008 over co-occurrence (CI crosses zero) — an order of magnitude smaller than the seed-42
result and not statistically distinguishable. The #330 gain is **not robust across Stage2 seeds**:
the seed-42 weighted arm's advantage (including its L1-beam gain) was seed-specific. Under the
pre-registered criterion the replication **fails**; the weighted-distance mechanism should not be
promoted on the #330 evidence alone.

## Limits

Two seeds (42, 43) with one run each (the frozen no-replication policy); the Stage3 seed is fixed
by protocol; the Stage2 seed changes the SID and hence the whole downstream pipeline; the user
intervals are within-seed, not cross-seed confidence; the weighted table reuses the #291 proxy.

Artifacts: `STAGE2_RESULTS.json`, `STAGE3_RESULTS.json`, `EVAL_331.json`, `LAYERS_331.json`,
`CROSS_SEED.json`, `PNC_331.json`, scripts `analysis_331.py`, `layers_331.py`; R2 archives per arm.

## R2 archives (§6b)

r2:genrec/125/ (brW43), r2:genrec/126/ (brS243), r2:genrec/127/ (brS143); each with the
decode trace rank_mismatches = 0.
