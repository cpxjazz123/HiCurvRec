# Issue #338 — RUN LOG

## Acceptance list (frozen from the issue body, sha256 9a1082efc0b32ba1…)

C1. Bind R2 123 (dcb68899, SID a4aae887) and R2 119 (base, c2421a21) by the full hashes; recompute
    the #337 population (the new shared 2,212, the lost 694, the net 1,518, the L1 ΔP +0.06128); the
    holdout ΔP +0.03810 as the independent generalization; the training-exposed edges separate; the
    differences recorded if the list/definition cannot be reproduced.
C2. Label each pair in the frozen directed training graph: the direct edge (the same/reverse), the
    common predecessors, the common successors, the directed 2-hop chain, the closed triangles; the
    closed vs open by the endpoints' direct edge; the direction/role/counting rules; the holdout/test
    edges never back-filled; the multi-label coverage and the additive disjoint signatures with the
    frozen precedence.
C3. Per class: the positive total, the both shared, the only dcb, the only base, the neither; the
    net; the within-class net lift; the contribution to the overall ΔP; the anchor-paired 95 % CI;
    the volume vs the lift separation.
C4. The matching/stratification by the co-occurrence intensity, the endpoint frequency/degree, the
    edge direction and the baseline bucket; the common support/coverage; the two positive
    populations compared; the archived-group difference not attributed to a single mechanism; the
    topology enrichment not equated with the recall gain.

## INFRA_MODE

FROZEN: the issue body reads "只读分析现有 2018 产物,不重训、不改 SID、Sinkhorn 或正式解码".

## Training decision

No training: the acceptance is recomputed from the archived SIDs (issue paragraph 1).

## Assets reused

`assets/behavior_graph_2018` (the directed/undirected 2018 training graph, the sha256 in its
metadata); the archived SIDs read-only.
