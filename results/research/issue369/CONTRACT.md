# Issue #369 CONTRACT — coarse-code two-hop diffusion matching

Status: frozen before implementation. Every production function must obey this file; a deviation requires changing this
file first with date and reason, not silently relaxing an assertion.

## 1. Paper comparison

Reference: Gasteiger, Weißenberger, Günnemann, *Diffusion Improves Graph Learning*, NeurIPS 2019
(`https://proceedings.neurips.cc/paper_files/paper/2019/file/23c894276a2c5a16470e6a31f4618d73-Paper.pdf`).

| Module | Paper (§2, Eq. 1) | Official GDC implementation | This project (issue #369 text) |
|---|---|---|---|
| Diffusion definition | `S = Σ_{k=0}^∞ θ_k T^k`, `Σ θ_k = 1`, eigenvalues of `T` in `[0,1]` | heat kernel / PPR coefficients, top-k sparsification (`k=64` or `128`), then renormalise | finite two-step `S = P + 0.5 P²` with `P = D^{-1}A`; the issue fixes the finite adaptation, so the final row is renormalised after truncation |
| Transition | `T_rw = A D^{-1}` (column-stochastic) or `T_sym = D^{-1/2} A D^{-1/2}` | usually `T_sym` | `P = D^{-1}A` (row-stochastic); on an undirected graph this is the transpose of `T_rw`, so the two-step support is the same |
| Sparsification | top-k / ε-threshold, then symmetric or random-walk normalisation | top-k per row | top-32 per anchor, `item_id` tie-break, remove the anchor, keep true weights, renormalise to a distribution |
| Use | new graph passed to a GNN | new graph | supervision target for the first-level coarse-code soft assignment |

Why the difference: the issue pre-registers the finite `P + 0.5 P²` adaptation and top-32 support for this frozen RQ
recipe. `Σ θ_k = 1.5` is not a probability, but the target is a **score** that is renormalised after truncation, which
is exactly the paper's sparsify-then-renormalise order. The mechanism never builds a dense all-item matrix.

## 2. Frozen graph

- Input: `results/stage0_build_parquet_2018/{items,train}.parquet`.
- `items.parquet` `item_id` must be exactly `0..N-1`; `N = 9,922`.
- For each user take the row with the longest `seen_history` (`idxmax`; ties keep the first training row), form
  `seq = seen_history + [target]`, add each adjacent unordered pair, drop self-loops, and sum bidirectional counts.
- Edge array: `int64`, rows `(min_id, max_id, count)`, sorted lexicographically by `(min_id, max_id)`.
- Serialisation for SHA: `edges.tobytes()` on little-endian int64.
- Frozen train sha256: `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`.
- Frozen graph sha256: `84282ee1eb1ffe697ea936521344737516a2f3e8d385610150d2013a6027513e`.
- Frozen counts: 115,364 edges, 9,913 items with at least one edge, 9 isolated items, total weight 131,837.
- Any mismatch is a hard `ValueError`; the graph interface never silently falls back.

## 3. Diffusion target

For anchor `i` (non-isolated):

```
d_i    = Σ_j A_ij
P      = D^{-1} A                  (P_ij = A_ij / d_i)
S_i    = P_i + 0.5 * (P^2)_i
S_ii   = 0                         (remove the anchor)
keep the top-32 entries of S_i     (ties: smaller item_id first)
p_i    = kept weights / Σ kept weights, float32
```

- Rows with `d_i = 0`, no kept entry, or `Σ kept = 0` are skipped.
- Every kept row sums to 1 within `1e-6`; the strongest entry is > 0.
- Deterministic: rebuilding from the same parquet reproduces identical `anchor_ids`, `support_ids` and `target_probs`.
- Target arrays: `anchor_ids` `int64 [A]`, `support_ids` `int64 [A,32]` padded with `-1`, `target_probs`
  `float32 [A,32]` (zero on padding). Support ids are sorted by descending weight with `item_id` tie-break.

## 4. Coarse soft assignment

For the first codebook `E1 ∈ R^{256×32}`:

```
d_mk = ||z_m||^2 - 2 z_m · E1_k + ||E1_k||^2      (m = anchor or support item)
q_m  = softmax(-d_m / 0.2)                        float32, temperature 0.2
```

- `q` is computed from the **existing** first-layer codebook (`rq.vq_layers[0].get_code_embs()`); no new codebook,
  no replacement of the hard assignment.
- The model distribution over the support set of anchor `i`:

```
s_ik      = q_i · q_k                              (k ranges over the support of i)
p_hat_ik  = s_ik / max(Σ_k s_ik, 1e-12)            float32, denominator guard
KL_i      = Σ_k p_ik * (log p_ik - log p_hat_ik)   (p_ik = 0 terms contribute 0)
L         = mean_i KL_i over anchors with a valid support and denominator
```

- Gradient path: `L` → `q` (anchor and support) → encoder output and `E1`; the first-layer codebook and the encoder
  must both receive finite, non-zero gradients. No gradient may reach codebooks 2/3 through this term.
- The term is multiplied by the inherited `behavior_weight(epoch)` (0.20 max, ramp starting at epoch 500) before
  `backward`; nothing else about the optimizer changes.
- If the weight is zero, the mechanism performs no forward pass and the public RQ computation is itemwise identical.

## 5. Monitored diagnostics

Per epoch record: mean `max_k q_ik` of anchors (soft confidence), mean perplexity `exp(-Σ q log q)`, number of distinct
argmax codes among anchors, number of valid support rows, KL. A near-uniform assignment is a warning, not activation:
if `mean max_k q` approaches `1/256` and the distinct-argmax count falls, record the degeneration rather than treating
it as success.

## 6. Known-answer fixture (hand computed)

Weights: `(0,1)=2`, `(1,2)=2`; degrees `d0=2, d1=4, d2=2`.

| anchor | S row (0,1,2) | support after removal | target |
|---|---|---|---|
| 0 | (0, 1.0, 0.25) | {1, 2} | (1, 0.8), (2, 0.2) |
| 1 | (0.5, 0, 0.5) | {0, 2} | (0, 0.5), (2, 0.5) |
| 2 | (0.25, 1.0, 0.25) | {0, 1} | (1, 0.8), (0, 0.2) |

Soft-assignment fixture: one-dimensional codebook `E1 = [[0.0],[1.0]]`, latent `[0.9]`; distances `d0=0.81`,
`d1=0.01`; `q = softmax(-d/0.2) = [e^{-4.05}, e^{-0.05}] / Z`, so `q1 = 0.9820137900379085`.

KL fixture: `p = [1,0]`, `q_a·q_s = [0.9,0.1]` → `p_hat = [0.9,0.1]`, `KL = ln(1/0.9) = 0.10536051565782628`.

## 7. Required tests

1. `tests/test_known_answers.py`: tiny graph table above; target row sums; isolated item; tie-break by item_id;
   soft-assignment values; KL value; malformed graph rejection.
2. `tests/test_reference.py`: independent pure-Python reference (path enumeration, no numpy, no torch) vs production
   on random graphs and against the real frozen graph SHA.
3. `tests/test_gradients.py`: real RQVAE instance, real loss, finite non-zero encoder and first-codebook gradients;
   zero gradient on codebooks 2/3; weight-zero toggle leaves the public forward outputs unchanged.
4. `tests/test_mutation.py` + `MUTATIONS.md`: ≥5 injected defects, each caught by a named assertion.
5. Real-entry smoke through the existing Stage2 server: one epoch, gradient probes, finite losses.
