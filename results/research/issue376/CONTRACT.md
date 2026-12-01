# Issue #376 CONTRACT — prefix-conditioned fine-layer diffusion

## 1. Graph and full support

- Inputs: frozen `results/stage0_build_parquet_2018/{items,train}.parquet` (SHA `bec0dd07...`, `813b24b...`).
- Edges: per-user longest history plus target, adjacent unordered pairs, self-loops removed, bidirectional counts
  summed; serialisation `(min_id, max_id, count)` little-endian int64; graph SHA must equal `84282ee1...`.
- `P = D^{-1}A`; `S = P + 0.5 P²`; remove the anchor; keep every positive entry (**full sparse support**, not top-32).
- Storage: CSR with `indptr int64`, `indices int32`, `weights float32`, row order by `item_id`; content digest over
  the concatenated arrays + item ids + graph SHA. The loader verifies train/items/graph SHA and the content digest.
- The full support is the candidate set; the same-parent filter runs **before** the top-32 truncation.

## 2. Layer targets (computed at every auxiliary loss call)

Using the public first/second codebooks and the encoder output `z`:

```
h1 = argmin_k ||z - E1_k||²                      (detached)
r2 = z - E1[h1]                                 (E1[h1] detached)
h2 = argmin_k ||r2 - E2_k||²                     (detached)
```

- L2 support: keep support items with `h1(j) == h1(anchor)`.
- L3 support: keep support items with `h1(j) == h1(anchor)` and `h2(j) == h2(anchor)`.
- Remove the anchor, drop non-positive weights, sort by `(-weight, item_id)`, take 32, renormalise to a
  distribution. Rows with fewer than two supports are skipped (no loss, no gradient).

## 3. Soft code distribution and KL

For each level `l ∈ {2,3}` with residual `r_l` (entering that level; parent code embeddings detached):

```
d      = ||r_l||² - 2 r_l E_l^T + ||E_l||²
q      = softmax(-d / 0.2)                      (FP32)
p_hat  = normalise(q_anchor · q_support) over the filtered support (denominator guard 1e-12)
L_l    = mean over valid rows KL(p_graph || p_hat)
L      = mean of the valid layer means (both valid -> equal weight; one -> that one; none -> zero)
```

- Gradients: `z` -> encoder; `E_l` -> current fine codebook. `E1/E2` parents are detached; the auxiliary term
  must not update them. The public hard assignment, Sinkhorn cost, SID length and export are untouched.
- Loss is multiplied by `behavior_weight(epoch)` (0.20 max, ramp from epoch 500) before backward.
- KMeans init uses `random_state=42`.

## 4. Paper comparison

Gasteiger et al., NeurIPS 2019, §2 Eq. (1) `S = Σ θ_k T^k`; this issue pre-registers the finite
`P + 0.5 P²` two-step with row renormalisation after prefix filtering (same adaptation as #369). The
difference is the **support conditioning**: #369 used the global top-32, #376 filters the full sparse support by
the current hard parent prefix before truncation, and supervises L2/L3 instead of L1.

## 5. Known-answer fixtures

- Tiny sequences `[[0,1,2],[0,1],[2,1]]`: edges `(0,1,2),(1,2,2)`; full support rows as in the #369 table
  (anchor 0: `{1:1,2:0.25}`, anchor 1: `{0:0.5,2:0.5}`, anchor 2: `{1:1,0:0.25}`), normalised.
- Soft assignment: codebook `[[0],[1]]`, latent `[0.9]` -> `q1 = 0.9820137900379085`.
- KL: `p=[1,0]`, `q_a·q_s=[0.9,0.1]` -> `0.10536051565782628`.
- Prefix filter toy: two supports with hard `h1` equal to the anchor and one different -> only the equal ones
  remain; a row with one equal support is skipped.

## 6. Required tests

1. `tests/test_finehop_known.py`: full-support graph, prefix filter before top-32, row sums, isolated/single skip,
   soft assignment, KL.
2. `tests/test_finehop_grad.py`: L2 -> encoder+L2 codebook, L3 -> encoder+L3 codebook, no L1/parent grads;
   auxiliary off no-op.
3. `tests/test_finehop_mutation.py`: >=5 injected defects (mask order, self inclusion, normalisation, KL direction,
   temperature, denominator guard) caught by named assertions.
4. Real graph/support SHA and coverage counts; real-entry 1-epoch smoke and mechanism-active 2-epoch smoke.

## 7. Public hard assignment for parent prefixes (issue #377)

- `finehop.loss` now obtains `tokens = raw_module.rq(z.detach(), infer_use_sk=False)` under `no_grad`, with the
  per-layer `_skip_ddp_reduce` guard; this is the public RQ hard-assignment path, no state update.
- The frozen `RQLayer` enables Sinkhorn only on the **last** level (`use_sk = level == codebook_num-1`). L1/L2 have
  `use_sk=False`, so parent prefixes are argmin under the public path; L3 Sinkhorn is not a parent prefix.
- Real-checkpoint parity (`results/research/issue376/test_parent_parity.py`): 9,922 items, h1/h2 mismatches **0**;
  `l1_use_sk=False`, `l2_use_sk=False`, `l3_use_sk=True`; crafted active-Sinkhorn vs argmin differs on 8,905 L3 items.
  The previous Stage2 SID/result is therefore behavior-identical and is not retrained.
