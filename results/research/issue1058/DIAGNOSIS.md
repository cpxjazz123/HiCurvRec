# Issue #1058 diagnosis

## Inherited context

- #1053 closed with the v23 gate diagnosis; #1057 created always-ON v23 trees.
- #849 found no legal v23 operator choice dominating all five motifs; that is a
  v23 operator-grid result, not a proof against a different locus.
- #1056 is an independent Stage2 admission infrastructure blocker and is not
  modified here.

## Hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | A pure-manifold per-node scalar can modulate diffusion edge weights without graph curvature and produce a non-degenerate target. | SUPPORTED (mechanism only) | `TREE_MANIFEST.json` ON identities; all five target digests differ from frozen |
| H2 | `c=0` or `g=0` returns the Phase 1 target bitwise. | RESOLVED | five `test_v24_zero_target_*.py` tests; 5 passed |
| H3 | Edge weights remain positive, bounded, symmetric, zero-diagonal. | RESOLVED | five `test_v24_edgeweight_*.py` suites; 20 passed |
| H4 | The v24 target improves Stage3 hits@10. | UNTESTED | formal training is forbidden by this issue |

## Six pre-training questions

1. **Problem:** v23's kernel is applied as a fixed target transform; test a different locus, diffusion edge weights.
2. **Evidence:** #1053/#1057 showed the v23 target transform is motif-dependent; no edge-weight-only v24 candidate exists.
3. **Mechanism:** coordinate-chart curvature changes only the diffusion adjacency, before the frozen zero-diagonal/SVD path.
4. **Difference:** v23 alters the full kernel score; v24 multiplies edge weights with a bounded positive manifold scalar and has a direct zero-curvature identity.
5. **Metric (next stage):** Stage3 hits@10 by L1/L2/L3; not measured here.
6. **Knowledge if it fails:** distinguishes target-kernel failure from diffusion-edge-weight failure, and records whether pure-manifold edge curvature can be a safe no-op at zero.

## Uncertainty

No formal Stage2/Stage3 was run, so H4 remains untested. The edge-weight
fingerprints and ON target identities are implementation evidence, not efficacy
evidence.
