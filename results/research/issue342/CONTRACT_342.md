# Issue #342 — mechanism contract (frozen before implementation)

## The quadruple deviator

For a quadruple (A, M, B, C), with B and C neighbours of M and A ≠ M a reference point:

$$\Delta_d = d(A,M)^2 + \frac{d(B,C)^2}{4} - \frac{d(A,B)^2 + d(A,C)^2}{2}$$

Δ_d = 0 exactly when M is the Euclidean midpoint of B and C for every A (the parallelogram law):
the quantity measures the departure of M from the midpoint of B, C, independent of A up to the
squared distances. The graph target uses the same formula with the frozen training graph's
unweighted shortest-path distances; the prediction uses the encoder's Euclidean latent distances.
Δ_enc is **not** an intrinsic sectional curvature of the Euclidean space (as the issue states).

## Data selection (frozen file `results/research/issue342/midpoint_342.npz`)

- The graph: `tools/graph_infra/behavior_graph_2018.load()` (the training-visible 2018 graph, the
  undirected component; the edge weights are the training co-occurrence counts).
- For each M with at least two undirected neighbours: one (B, C) neighbour pair drawn with seed 42;
  A a reference node drawn with seed 42 from the nodes connected to M (finite distances), A ≠ M.
- The distances by `scipy.sparse.csgraph.shortest_path(unweighted=True, directed=False)`; the
  quadruples with an unreachable pair are dropped and the drop count is recorded (connectivity).
- Records: for M and for A: whether the node is a graph geodesic midpoint of some pair
  (d(B,M)+d(M,C) = d(B,C) and d(B,M)=d(M,C)); the per-source coverage of the frozen quadruples;
  the Δ_graph distribution; the normalization means/stds of Δ_graph and of Δ_enc.
- Δ_enc scale: the baseline encoder's latent distances on the same quadruples (the frozen
  checkpoint `_runs/stage2_dcb…/TIGER_2018_beh_rq/result/rqvae_best.pth`, `encoder` only).
- The held-out quadruple set: a disjoint sample (different seed stream) for the alignment-error
  evaluation; never used in training.
- The control targets: within each matched layer the Δ_graph values are permuted with seed 42.
  The layer key = (the co-occurrence bucket of the (M,B)/(M,C) training weights, the degree bucket of
  M and of A, whether (M,B,C) is a closed triangle, whether B,C are adjacent). The per-layer target
  distribution is preserved by construction; the fixed-point fraction (a target that keeps its own
  value) and the mean |Δ_target − Δ_original| are recorded (the target differences).

## The loss

z_g = (Δ_graph − μ_g) / σ_g, z_e = (Δ_enc − μ_e) / σ_e (μ, σ frozen from the training data).
`aux = Huber(z_e − z_g, δ=1)` (the mean over the quadruple batch). Coefficient `AUX_COEFF = 1.0`.

## Gradient balance (pre-registered, #312/#313)

- The auxiliary gradient is computed with `torch.autograd.grad` on the encoder parameters only and
  added to `.grad` after scaling: `scale = min(1, AUX_GRAD_CAP * ||g_native_encoder|| / ||g_aux||)`
  with `AUX_GRAD_CAP = 0.10` — the auxiliary encoder gradient is at most 10 % of the native encoder
  gradient at every step.
- Near-zero native gradient fallback: if `||g_native_encoder|| < AUX_GRAD_FLOOR = 1e-12`, the
  auxiliary contribution is skipped for that step.
- `AUX_COEFF = 0.0` must reproduce the baseline's loss and gradients exactly (the zero-coefficient
  test); the coefficient is never tuned.

## Unchanged

The model (`model/` byte-identical), the sampling (the item batches + the item-identity pairs), the
codebooks/KMeans/Sinkhorn, the SID export (`_extend_collisions`), the optimizer/schedule, seed 42,
1000 epochs. The mechanism adds only: the quadruple file + the encoder-only auxiliary loss + the
monitoring records.

## Tests (mandatory, tests/midpoint/)

The known-answer Δ on a hand-computed 4-node graph (the expected value written literally); the
Huber and the normalization; the permutation (the per-layer distribution preserved, the identity
count, the degenerate singleton layers); the zero-coefficient native equality; the gradient cap and
the fallback; the data isolation (the valid/test splits never read); the directional gradient
response (the aux step reduces the mismatch on the quadruples); the mutation suite (≥ 5 mutations:
the sign, the factor 1/4, the reduction, the mask, the permutation no-op).
