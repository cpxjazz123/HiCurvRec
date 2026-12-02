# Issue #485 contract

## Mechanism

Candidate `TIGER_2018_graphsq_rq` copies `baseline/TIGER_2018_graphcoord_rq` and adds one
training-only path: a scalar linear readout `sq_head` reads the **L2 residual hard-code dual
vector** and regresses the degree-corrected 4-ring square-clustering coefficient `C4(v)`.

For an encoded item vector `x`, after the frozen GraphCoord L1 hard code `q1`:

$$r_2^{\text{det}} = x - q_1.\text{detach()}, \qquad
q_2^{\text{dual}} = e_{k_2} + \big(r_2^{\text{det}} - r_2^{\text{det}}.\text{detach()}\big),$$

$$\mathcal{L}_{sq} = w_{sq}(\text{epoch}) \cdot
\text{Huber}_{1.0}\big(\text{sq\_head}(q_2^{\text{dual}})[M], y_{sq}[M]\big),$$

where `k2` is the same L2 hard index used for the public SID, `e_k2` is its L2 codebook row,
and `M` is the degree>=2 mask (9,882 of 9,922 nodes; 9 isolated + 31 leaves excluded).
Forward values equal `e_k2`; backward reaches the encoder and `vq_layers[1].embed.weight`
only (L1/L3 codebooks, decoder and GraphCoord head are detached for this term).

`w_sq` is `0.0` through epoch 500 and ramps linearly to `0.01` at epoch 1000. The original
GraphCoord 32-d coordinate head and its `0.0→0.02` ramp are unchanged. At `w_sq=0` the
training path is the baseline four-tuple path.

## Target

`C4(v)` is the Lind–González–Herrmann square clustering coefficient on the frozen binary
2018 training graph:

$$C_4(v)=\frac{\sum_{u<w\in N(v)}q_{uw}^{(v)}}
{\sum_{u<w\in N(v)}\left[q_{uw}^{(v)}+(d(u)-1-a_{uw}-q_{uw}^{(v)})_+
+(d(w)-1-a_{uw}-q_{uw}^{(v)})_+\right]},$$

with `q_uw` the common neighbours of `u,w` other than `v`. Targets are standardized by
`floor(log2 d)` degree bucket, clipped to `[-3,3]`, and hash-bound in
`results/research/issue485/square_cluster_target.npz` with hash
`17613ce2aec92d7c5f95ecf62b487e27a14bc8cf3b29091167740eb78ce20e9d`.

## Root cause targeted

The #482 trace shows the largest regression against R2 163 is at L2: L2 first failures
rose `8,108 -> 8,364` and conditional `L2|L1` fell `0.3490 -> 0.3331` while L1 and L3
improved. R2 123 vs R2 163 paired swaps also concentrate the net advantage at L2 (+54)
and L3 (+27). The intervention therefore targets the L2 residual hard code, not L1
initialization and not a global recoding.

## Causal path and falsifiable predictions

- The L2 dual vector gives a gradient from a local 4-ring role to the encoder and the
  selected L2 codebook row, while leaving the L1/L3 hard codes and GraphCoord head
  untouched.
- Prediction: if L2 ordering is the bottleneck, `test_R@10` exceeds R2 163
  (`0.10293880187308252`), or at minimum L2 first failures and conditional `L2|L1`
  improve without a compensating L1 loss.
- Null: if the term only perturbs the encoder without moving L2 assignment, the L2
  first-failure count and `sq_audit_swap_delta` will be indistinguishable from baseline.
- Non-popularity: after degree-bucket standardization, `|Pearson(y_sq, log(1+d))| < 0.05`
  and `|Spearman(y_sq, d)| < 0.05`; pure 4-cycle nodes have `C4=1`, pure 5-cycle nodes
  with the same degree and zero triangles have `C4=0`.

## Frozen protocol

1000 Stage2 epochs, four ranks, 1024/rank (global 4096), seed 42, Sinkhorn last level,
KMeans `random_state=42`, Stage3 150 epochs / beam 20 / seed 42, single formal run, no
seed sweep, no retune. Inputs and their hashes are the four assets stated by issue #485.

## Six pre-training answers

1. **Problem**: L2 residual hard-code ordering is the actionable regression class.
2. **Evidence**: #482 same-run trace: L2 first failures `8,108 -> 8,364`, conditional
   `L2|L1` `0.3490 -> 0.3331`; paired R2 123/163 swap advantage at L2 +54.
3. **Why this mechanism**: `q2_dual` exposes the L2 hard choice to a local 4-ring role
   while keeping the public L2 index unchanged in forward value.
4. **Difference from #482**: #482 supervised L1 with 1-hop fragmentation; this is a
   different topology (4-ring square closure), a different hard level (L2), and a
   different gradient destination (L2 codebook + encoder, not L1 codebook).
5. **Metric**: Stage3 `test_R@10` on the same 24,772 rows, L2 first-failure count,
   conditional `L2|L1`, `sq_audit_loss` / `sq_audit_swap_delta`.
6. **Knowledge if negative**: separates "L2 codebook availability" from "L2 ordering"
   and bounds whether a 0.01 local 4-ring term can move the L2 hard assignment.
