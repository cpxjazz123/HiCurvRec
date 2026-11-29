## #331 — result: the weighted-distance gain does NOT replicate at seed 43

Pre-registered seed 43 for all three arms (same frozen tables/anchors/negatives/losses/model/
Sinkhorn/Stage3 protocol; only the Stage2 seed changed). Stage3 (n = 24,772, same test users):

| arm | test_R@10 |
|---|---|
| brW43 (weighted) | 0.077507 |
| brS243 (unweighted curvature) | 0.077063 |
| brS143 (co-occurrence) | 0.076659 |

Paired bootstrap: **vs unweighted +0.000444 [−0.002422, +0.003472]**; **vs co-occurrence +0.000848
[−0.001939, +0.003634]**; Holm p 0.399 / 0.551 — **neither comparison passes** (the seed-42 #330
gains were +0.011747 [+0.008679, +0.014736] and +0.013887 [+0.010898, +0.016955]).

Layers: the seed-42 L1-in-beam advantage (0.2471 vs 0.2174, +2.97 pp) becomes 0.2196 vs 0.2218
(−0.22 pp); the full-SID advantage (0.0910 vs 0.0792) becomes 0.0789 vs 0.0790. The seed-42
L1-survival-to-recall phenomenon does not repeat.

Stage2 P/N/C: weighted P 0.152713/0.007010/0.043640 vs 0.155498/0.007405/0.053417 and
0.156951/0.008241/0.055332 — the weighted arm's P is lowest in both seeds, so the Stage2 P/N/C
does not predict the Stage3 outcome.

**Conclusion**: the #330 weighted-distance gain is seed-dependent, not robust; under the
pre-registered criterion the replication fails. R2: r2:genrec/125/ (brW43), 126/ (brS243),
127/ (brS143), decode traces rank_mismatches = 0. Evidence: `results/research/issue331/`.
