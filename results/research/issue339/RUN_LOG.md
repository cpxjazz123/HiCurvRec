# Issue #339 — RUN LOG

## Acceptance list (frozen from the issue body, sha256 69ffef31ace9fab5…)

C1. Bind R2 123 (dcb68899, SID a4aae887, the beh_rq Stage3 Nov-29-2026_19-23-18) and R2 119 (base,
    SID c2421a21, the base_rq Stage3 Nov-29-2026_17-30-44) with the full hashes; verify the Stage3
    protocol; align by the stable sample identity (the test.parquet global row); reproduce the
    recalls and the #338 topology/L1-sharing reconciliation. The independent holdout behavior graph
    cannot be item-bound to the Stage3 samples; the #338 result stays outside this decomposition.
C2. The last-history→target relation, the frozen 2018 training graph, the #338 disjoint signatures;
    each subdivided into only-dcb / only-base / both / neither L1 sharing; the closed_triangle ×
    only_dcb the pre-specified main subgroup; the coverage and the unclassified ledger.
C3. Per subgroup: the true-L1 in beam, the L2/L3 stepwise retention and the first drop, the full SID
    in the final candidates, the item Top-10; the L2 on the both-L1 samples; the both hits, each
    unique, the paired net, the user-resampled 95 % CI; the sum over the disjoint cells reconciling
    to the overall Recall@10 difference.
C4. The co-occurrence/degree/direction/baseline-bucket-matched comparison of the closed triangle's
    new sharing vs the other topologies; the common support and the within-class effects; the
    sample share vs the per-sample advantage; the pre-registered rules; no holdout/test edges in the
    training graph.
C5. The distinction "the net hit and the closed-triangle new sharing co-occur" vs "the new sharing
    causes the hit"; the archived groups are not a single-factor control; no causal confirmation.

## INFRA_MODE

FROZEN: the issue body reads "只用已有 2018 SID、预测和 Stage3 trace,不重训或修改正式解码".

## Training decision

No training: the acceptance is recomputed from the archived traces (issue paragraph 1).

## Assets reused

`assets/behavior_graph_2018` (the frozen training graph); the archived SIDs/traces read-only.
