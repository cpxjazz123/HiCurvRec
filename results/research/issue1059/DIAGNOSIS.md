# Issue #1059 diagnosis and pre-training admission

## Inherited context

This issue continues #1058 and #1053. #1053 found v23 target transforms degrade
wedge/m4/recip; #1058 changed the locus to diffusion edge weights and produced a
single recip pilot with no formal training. H4 from #1058 is the hypothesis this
issue tests.

The current formal launch path is the owner-changed path committed at
`1913f6f47`: no one-epoch entry smoke and no automatic determinism probe. The
issue-required probes are run manually below; the stale `anticollapse` admission
blocker from #1056 is not imported by this path and is not modified here.

## Competing hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | A pure-manifold per-node scalar can modulate diffusion edge weights without graph curvature and produce a non-degenerate target. | SUPPORTED (mechanism only) | `results/research/issue1058/TREE_MANIFEST.json`; ON identity |
| H2 | `c=0` or `g=0` returns the Phase 1 target bitwise. | RESOLVED | `stage2_RQ-VAE/TIGER_2018_graphrecip_v24_edgeweight_active_rq/tests/test_v24_zero_target_recip.py` |
| H3 | Edge weights remain positive, bounded, symmetric, zero-diagonal. | RESOLVED | `.../tests/test_v24_edgeweight_graphrecip.py` |
| H4 | The v24 target improves Stage3 hits@10 over the Phase 1 recip baseline 2,136. | UNTESTED | this issue |
| H5 | The v24 target can produce a non-degenerate three-level SID (collision below the Stage3 hard gate) without changing model code. | UNTESTED | this issue |
| H6 | If H4 fails, the loss is attributable to a specific L1/L2/L3 layer rather than uniform noise. | UNTESTED | this issue |

The explicit null explanation is that the edge-weight transform is too weak or
misaligned and produces no advantage over the Euclidean baseline. H4/H5/H6 are
distinguishable with the Stage2 and Stage3 artifacts required by the issue.

## Six pre-training questions

1. **Problem:** test whether v24 edge weights improve recip beyond the Phase 1
   baseline, after v23 target transforms failed.
2. **Evidence:** #1053/#1057 show the v23 target transform is the wrong locus for
   recip; #1058 shows the edge-weight locus is implemented and zero-safe but
   leaves H4 untested.
3. **Mechanism:** the manifold scalar changes only diffusion edge weights before
   the frozen zero-diagonal/SVD target builder; it leaves the model and target
   geometry otherwise unchanged.
4. **Difference:** v23 transformed the full kernel score; v24 applies a bounded,
   positive edge multiplier and has a direct bitwise zero-curvature identity.
5. **Metric:** Stage3 hits@10 > 2,136, plus fixed L1/L2/L3 layer hits and SID
   collision/occupancy; negative results are classified by layer.
6. **Knowledge if it fails:** distinguishes a target-kernel failure from an
   edge-weight failure and records whether the edge perturbation preserves SID
   capacity; it becomes the mandatory diagnosis input for the next mechanism
   issue.

## Decision

Training is required: the acceptance metric is a new Stage3 result from a new
Stage2 SID. The run is single-shot, seed 42, no early stop and no tuning.
