# Issue #456 diagnosis

## Observed phenomenon (from issue, not causal)

On the same 24,772 test rows, R2 163 graphcoord has `Recall@10 = 0.10293880`
versus R2 123 behavior `0.10358469`. The gap is concentrated in L1: 6,536 vs
7,107 L1 entries; 18,236/24,772 rows first drop at L1. Conditional L2|L1 and
L3|L2 are 0.4622/0.8610 for graphcoord and 0.4293/0.8538 for behavior, so the
later levels are not the observed deficit.

## Competing hypotheses

| ID | Hypothesis | Status before implementation | Evidence |
|---|---|---|---|
| H1 | First-level assignment cost lacks a local topology term | UNTESTED | issue table only; no causal measurement |
| H2 | The deficit is entirely explained by the GraphCoord target/geometry, so changing L1 cannot help | UNTESTED | graphcoord target is already active; no assignment probe yet |
| H3 | Triangle closure is only a degree proxy; a tau bias cannot add independent signal | UNTESTED | requires degree-bucket tau variance and degree-vs-tau bias comparison |
| H0 | No change is needed; the L1 difference is noise | INCONCLUSIVE | 571-row L1 gap is a fixed-count observation, but no training evidence is claimed here |

## Low-cost checks performed before mechanism design

- Read the baseline assignment path: only the last RQ level has `use_sk=True` in
  `RQLayer`; the first level uses the same public `VQLayer`/Sinkhorn helper but
  with `sk_epsilon=-1`. The implementation therefore must add an explicit
  first-level soft-assignment probe without changing the frozen last-level
  Sinkhorn settings.
- Read the frozen 2018 graph asset and metadata: 9,922 nodes, 115,364 undirected
  edges, source `train.parquet` SHA `813b24be...`, `undirected.npz` SHA
  `21307d05...`.
- No validation/test interactions are read for `tau`.

## Six pre-training questions

1. **What problem?** L1 entry deficit of the graphcoord run under the frozen
   ranking protocol.
2. **Why this cause?** The issue's layered counts isolate the deficit at L1, and
   the baseline has no L1 topology term in its assignment cost. This is a
   plausible cause, not proven.
3. **Why this mechanism?** A code-side tau bias changes which first-level code a
   training item receives; the residual then carries the changed first code into
   later levels, without a new head or an extra loss.
4. **Difference from prior work?** #406/#391 used q2 motif-role readout, #414
   used L2 codebook initialization, and curvature work used edge weighting;
   none conditions the L1 assignment cost on triangle closure.
5. **Metric?** Code-level falsifiable tests here; the eventual decision metric is
   frozen Stage3 `test_R@10`, but training is outside this issue.
6. **If it fails?** We learn whether tau carries independent within-degree
   information and whether a first-level bias changes cost/allocation without
   perturbing later Sinkhorn configuration; that knowledge distinguishes H1/H3
   for the next issue.

## Remaining uncertainty

No training is authorized here. The observed L1 gap may still be caused by the
GraphCoord target, data order, or optimization; this issue only implements and
validates the mechanism and its code contract.

## Post-implementation evidence (2026-12-02)

- Full frozen 2018 graph: 9,922 nodes, 115,364 undirected edges; 9,882 valid
  nodes, 40 masked (degree < 2), 7,852 valid rows with `tau > 0`.
- `tau` mean 0.062256, std 0.069910; quantiles 0.25/0.50/0.75/0.90 =
  0.018182/0.047619/0.085531/0.133333. Degree buckets 2-5 through 51+ all have
  nonzero within-bucket `tau` standard deviation (0.1476/0.0704/0.0527/0.0377/
  0.0264), so tau is not a pure degree copy; replacing tau with degree changes
  the code-bias sequence in `test_tau_and_degree_give_different_biases`.
- Zero-eta candidate output is bitwise equal to the frozen graphcoord baseline
  for forward tensors, KMeans-initialized tokens and collision-extended SID.
- Nonzero bias changes the first-level cost, produces finite encoder and
  codebook gradients, and leaves level-2/3 Sinkhorn settings untouched.
- Four-rank gloo smoke: `DDP_OK world=4 bias_l1=0.01532132 loss=1.61590993`.

H3 is REFUTED as a "pure degree proxy" claim. H1 and H2 remain UNTESTED because
this issue does not authorize training or Stage3; no Recall improvement is
claimed.
