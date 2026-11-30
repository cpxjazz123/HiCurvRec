# Issue #344 — mechanism contract (frozen before implementation)

## Data (frozen under results/research/issue344/)

- The directed adjacent-event counts `c(a,y)` from the same 2018 training sequences: every
  consecutive pair of the `history` lists plus `(history[-1], target)`, duplicates counted (the full
  stream, not only the last-history pair).
- The candidate set per batch: the batch's unique successor items ∪ the fixed denominator (the top
  512 items by global in-degree). The per-anchor target:
  `q(y) = (c(a,y) + alpha) / sum_{y' in C}(c(a,y') + alpha)` with `alpha = 0.01`, over the shared
  candidate set `C`; the retained mass `sum_{y in C} c(a,y) / sum_y c(a,y)` and the coverage
  (whether all observed successors are in C) recorded; the smoothing fallback (the fraction of mass
  from alpha) recorded.
- The held-out set: the last 10 % of each user's sequence events? No — a disjoint held-out sample of
  adjacent pairs (the different rng stream), for the event-level ranking/NLL/Top-K evaluation.

## The loss

- The student representation: the existing residual trace (`_residuals_with_trace`, the quantized
  representation's differentiable proxy; the STE flows to the codebook embeddings).
- The head: independent source/target linear projections `W_s, W_t` (the residual dim 32 -> 32,
  Xavier init, no bias), `logits = (W_s r_a) @ (W_t r_y)^T / tau` with the frozen `tau = 0.07`.
- `loss = -sum_y q(y) log softmax(logits)_y`, averaged over the batch and the 3 levels.
- The schedule: the frozen beh_rq schedule (0 -> 0.20 from epoch 500); the zero-weighted case must
  reproduce the native reconstruction/quantization path exactly.
- The head, the counts and the candidates are training-only; the inference/SID export unchanged.

## Tests

The counts direction (c(a,y) != c(y,a) somewhere; the held-out check); the q sum = 1; the
forward/reverse logits differ for the same pair; the soft-target directional intervention (shifting
the counts toward a successor raises that successor's logit gradient direction); the data isolation
(the valid/test splits never read); the zero-weight native path identity; the real gradient paths
(the encoder + the codebook embeddings receive gradients; the head receives gradients; the decoder is
untouched beyond the shared trace); the mutation suite (>= 5: the sign, the normalizer, the
asymmetry removal (W_s = W_t), the smoothing removal, the candidate mask).
