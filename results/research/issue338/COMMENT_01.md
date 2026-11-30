## #338 — result: the dcb L1 sharing gains are dominated by the closed-triangle topology

The #337 population is reproduced exactly: 24,772 pairs, the new shared 2,212, the lost 694, the L1
ΔP +0.0612789; the holdout behavior-edge ΔP **+0.0380981** (the #337 RNG consumption order
reconstructed, the split identical).

The disjoint topology signatures (the frozen precedence closed_triangle > open_direct_edge >
open_two_hop_chain > open_common_predecessor > open_common_successor > none; the additivity
verified: the net contributions sum to +0.06128):

| signature | pairs | net | within lift | contribution [95 % CI] |
|---|---|---|---|---|
| closed_triangle | 4,274 | 841 | **0.1968** | **0.03395 [0.1827,0.2110]** |
| open_two_hop_chain | 10,110 | 321 | 0.0318 | 0.01296 [0.0258,0.0376] |
| none | 8,189 | 239 | 0.0292 | 0.00965 [0.0232,0.0358] |
| open_common_predecessor | 1,248 | 66 | 0.0529 | 0.00266 |
| open_common_successor | 812 | 33 | 0.0406 | 0.00133 |
| open_direct_edge | 139 | 18 | 0.1295 | 0.00073 |

The **closed triangles** dominate (55 % of the ΔP; a 6.7× enrichment over the none baseline); the
two-hop chains add mainly volume (the lift ≈ the baseline); the none class is the global shift. The
co-occurrence strata: the 2+ cooc pairs Δ +0.2026 (the repeated edges carry the strongest lift); the
degree strata are similar (+0.05–0.07). The holdout behavior edges: the closed lift 3.88 pp vs the
open direct 3.68 pp — the closed structure's advantage persists weakly. This is a topology
attribution of the archived-group difference, not a recall claim. Evidence:
`results/research/issue338/`.
