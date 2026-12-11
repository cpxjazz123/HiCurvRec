# Issue #1060 diagnosis — v25 L1-preserving two-scale edge weights

## Inherited evidence

#1059 measured the v24 pilot at 1,953 full hits@10 vs the 2,136 Phase 1
baseline. The same-run trace shows the loss is concentrated at L1:
11,604 → 9,957 L1 survivors (-1,647), while `L2|L1` +0.0027 and `L3|L2` +0.0318
are slightly better. That rules out a uniform degradation and points at coarse
assignment perturbation.

## Competing explanations

| id | statement | status | evidence |
|---|---|---|---|
| H1 | A pure-manifold per-node scalar is well-defined on the frozen target and zero-safe. | SUPPORTED | #1058 tests; `test_v25_zero_target_recip.py` |
| H2 | v24's loss is an L1 coverage loss, not a uniform L1/L2/L3 loss. | SUPPORTED | #1059 `LAYER_DIAGNOSIS.md` |
| H3 | A motif-independent local/long-range partition can keep local weights exactly 1. | SUPPORTED (mechanism only) | `test_v25_edgeweight_recip.py` |
| H4 | Restricting the curvature kernel to long-range edges preserves L1 better than v24. | UNTESTED | this issue is implementation-only |
| H5 | v24's small `L2|L1`/`L3|L2` advantages survive if local edges are untouched. | UNTESTED | this issue is implementation-only |

Explicit null: the global edge multiplier was not the cause; v25's long-range-only
application will also fail because the damage comes from the target geometry,
not the edge class. H4/H5 remain distinguishable only in the next (training)
issue.

## Why this is not another v24 variant

v24 multiplies **every** edge. v25 leaves the mutual-top-k local edges at
`w'=w` and applies the kernel only outside that set, using a rule derived from
the frozen graph and the frozen manifold chart. It is a different restriction
class with a different zero/identity boundary and a direct L1-preservation
invariant (`kernel_local_all_one`), not a reparameterised global multiplier.

## Six pre-training questions

1. **Problem:** stop v24's L1 coverage loss.
2. **Evidence:** #1059 layer hits show L1 is the dominant deficit.
3. **Mechanism:** keep local diffusion edges unchanged and perturb only
   long-range edges, so coarse local structure is preserved.
4. **Difference:** v24 modified all edges; v25 has an explicit local class with
   `K=1`, and an identity test for it.
5. **Metric (next issue):** recip Stage3 hits@10 and L1/L2/L3 layer hits.
6. **Knowledge if it fails:** separates "edge curvature is harmful" from
   "global application is harmful", and records whether L1 preservation is
   achievable through edge weighting at all.

No training is performed in this issue.
