# Issue #336 — RUN LOG

## Acceptance list (frozen from the issue body, sha256 7245e74b6d4dbd35…)

C1. Exact per-R2 bindings (123 = beh_rq/dcb68899, SID a4aae887, R@10 0.103585; 121 = beh_rq/2ad97bf6,
    SID a75ce44b, 0.077184; 117 = brLH, SID ab949411, 0.078274); resolve the #335 121/123 path
    mixing; no substitution by arm name or the latest run; reproduce the three archived scores.
C2. Same-L1 item relations (the same catalogue, the training behavior graph and the training
    sequences): the predecessor-distribution similarity, the no-direct-edge-but-similar-history
    share, the directed closed triangles/open forks/chains, the direct co-occurrence control, the
    bucket/frequency matching and the within-bucket permutation reference.
C3. Same-L1's L2 structure: the same-L2 vs different-L2 context divergence with the parent-prefix
    quota/frequency controls; the L2 occupancy and the full-SID collision.
C4. The decode alignment on the same samples: 123 vs 121 main, 117 the direction check; the
    both-true-L1 samples; the L2 retention, the full SID, the top-10, the one-side-only hits;
    the uncertainty via the user-paired intervals and the post-control effects; the structure vs
    the Stage3 training difference separated; the 121 binding gap handled explicitly (it is
    verifiable here by the exact stage2 run).

## INFRA_MODE

FROZEN: the issue body reads "只分析已有 2018 归档，不训练 Stage2 或 Stage3、不改 SID、正式解码及
Sinkhorn" (analysis-only).

## Training decision

No training: the acceptance is recomputed from the archived SIDs/traces (issue paragraph 1).

## Graph source

The infra behavior graph `results/research/behavior_graph/` is the 2023 construction (metadata:
E = the consecutive pairs of `results/stage0_build_parquet/train.parquet`). Issue #336 requires the
2018 training behavior graph, so the analysis applies the same frozen construction (consecutive
pairs, in order, undirected, deduplicated; the node id = the stage 0 item id) to the 2018
`results/stage0_build_parquet_2018/train.parquet`; the asset graph is not mixed (2018-only rule).
The higher-order counts use the sparse matrix powers.
