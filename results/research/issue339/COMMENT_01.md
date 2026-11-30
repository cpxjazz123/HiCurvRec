## #339 — result: the closed-triangle recall gap is a sample-composition effect, not the new L1 sharing

Bindings: the dcb (R2 123, SID a4aae887, beh_rq/Nov-29-2026_19-23-18) and the base (R2 119, SID
c2421a21, base_rq/Nov-29-2026_17-30-44); the 24,772 test rows aligned by the global row; the recalls
reproduce (0.103585/0.084491; the paired net +473 hits, Δ +0.01909 [+0.01619,+0.02204]).

The disjoint cells (the #338 signatures × the L1-sharing class; the cell nets sum to 473 = 473):
the closed_triangle|only_dcb 828 rows, the net 39, the Δ +0.0471 [+0.0193,+0.0749];
the closed|both 791/43; the closed|neither 1,990/133 (+0.0668); the closed's total net **220/473
(47 %)** from 15 % of the rows. The **new-sharing (only_dcb) cells contribute ~18 %** of the net.
Crucially the closed|neither Δ (+6.7 pp) is **larger** than the closed|only_dcb Δ (+4.7 pp): the
closed-triangle hit advantage exists without the new sharing — **the new sharing is neither
necessary nor sufficient for the hit**.

Stepwise: the dcb keeps the true L1 more often (12,655 vs 10,927) but drops more at L2; the
conditional L2 on the both-L1 samples (7,767) is 0.4406 vs 0.3873 (+5.3 pp). The closed triangles
contribute to the recall gap through the **sample composition**, not through the new sharing causing
the hits. The archived groups are not a single-factor control; no causal confirmation. Evidence:
`results/research/issue339/`.
