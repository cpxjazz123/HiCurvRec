# Issue #378 CONTRACT — frozen graph-diffusion coordinates + hard-quantized readout

## 0. Frozen inputs and identities

| item | path | sha256 |
|---|---|---|
| training table | `results/stage0_build_parquet_2018/train.parquet` | `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790` |
| item table | `results/stage0_build_parquet_2018/items.parquet` | `bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5` |
| content embeddings | `stage1_GeneEmbedding/output_2018/sentence_t5.npy` | `9203455102bb827891dd201add6c4fc6e479beadae4e9e055e6060befbf90a4b` |
| undirected graph CSR | `assets/behavior_graph_2018/undirected.npz` | `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b` |
| item mapping | `assets/behavior_graph_2018/item_ids.npy` | `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d` |
| graph metadata | `assets/behavior_graph_2018/metadata.json` | `7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2` |

The graph is the frozen 2018 training item graph. Its construction (consecutive pairs inside each history
plus the last->target pair, undirected, deduplicated, bidirectional counts) is the graph fingerprint recorded
in `metadata.json`; the builder verifies the metadata SHA, the CSR shape and symmetry, and rejects any other
input.

## 1. Diffusion coordinates

`A` is the 9,922 x 9,922 symmetric count adjacency. Let `d_i = sum_j A_ij`. For `d_i > 0`:

```
D^-1/2 = diag(d_i^-1/2)
S      = D^-1/2 A D^-1/2
G      = S + 0.5 * S^2
G_ii   = 0   for every i (diagonal removed)
```

Rows with `d_i = 0` (9 items) are isolated: their `S`, `S^2` and `G` rows are zero.

Truncated SVD with rank `k = 32`:

```
u, s, vt = scipy.sparse.linalg.svds(G, k=32, which="LM",
                                    v0=numpy.random.default_rng(42).standard_normal(9922))
sort columns by s descending
sign rule: for each u[:, j], find i* = argmax_i |u[i, j]|; if u[i*, j] < 0 multiply the column by -1
raw = u * s                # U * Sigma, shape (9922, 32), float64 then float32
```

Repeated singular values can make the individual columns within the degenerate subspace arbitrary; the
sign rule fixes the sign but not the basis. Tests therefore compare projectors/subspaces and pairwise
distances for repeated roots, never the raw columns. The built target is frozen and hash-bound, so the
training run never depends on a later SVD re-run.

For the 9,913 non-isolated rows, center and standardize each column:

```
mu_j = mean_{valid} raw[i, j]
sd_j = std_{valid} raw[i, j]          (population std, ddof=0)
coords[i, j] = (raw[i, j] - mu_j) / sd_j       if valid
coords[i, :] = 0                               if isolated
```

`sd_j == 0` is a failure; it is not silently replaced by 1.

## 2. Saved target and digest

`results/research/issue378/graph_coords.npz` stores:

| array | dtype/shape | meaning |
|---|---|---|
| `raw` | float32 [9922, 32] | U * Sigma before centering |
| `coords` | float32 [9922, 32] | standardized target; isolated rows are 0 |
| `mu`, `sd` | float32 [32] | column statistics over valid rows |
| `valid` | uint8 [9922] | 1 iff degree > 0 |
| `item_ids` | int64 [9922] | identity mapping (contiguous 0..9921) |
| `graph_sha256`, `train_sha256`, `items_sha256`, `metadata_sha256` | scalar string | frozen input identities |
| `seed`, `rank`, `second_order` | scalar int/float | 42, 32, 0.5 |
| `content_digest` | scalar string | digest over the arrays above |

The loader recomputes the content digest, verifies the four input hashes, verifies that `item_ids` is the
frozen contiguous mapping, verifies `coords[valid] == (raw[valid] - mu) / sd` within 1e-5, and verifies
`coords[~valid] == 0`. A mismatch is FAIL, not a repaired load.

## 3. Readout and loss

Let `z = encoder(x)`, and let `q_l = E_l[h_l]` be the selected code embeddings from the public quantizer
(hard indices `h_l`). The public cumulative quantized tensor is

```
phi = q_1 + q_2 + q_3          # torch, shape [B, 32]
```

`phi` is returned by the candidate's extended `RQVAE.forward(..., return_quantized=True)`; it is exactly
the `quantized_x` accumulated inside `RQLayer.forward`. Its backward path is the existing STE: the encoder
receives the first-level identity gradient, and the hard codebook lookup itself is non-differentiable.
The readout must not use the continuous encoder output `z` as a bypass.

Independent linear readout (initialized Xavier-normal, zero bias; not saved in the Stage2 checkpoint):

```
pred = W phi + b                # W [32, 32], b [32]
```

For the valid items in the batch (isolated items excluded; `mask` is the frozen `valid` flag):

```
r = pred - target
huber(r) = 0.5 r^2            if |r| <= 1
         = |r| - 0.5          otherwise          (delta = 1)
L_graph = mean over valid rows and all 32 components of huber(r)
```

If a batch has no valid row, `L_graph = 0` and it must not produce a gradient for the head or the encoder.
The head is registered in the existing AdamW optimizer with the model parameters (same lr, weight decay,
warmup and linear schedule).

Auxiliary weight (same ramp as the behaviour term, cap fixed by the issue):

```
w(epoch) = 0.02 * clip((epoch - 500) / (1000 - 500), 0, 1)
```

`w(epoch) == 0` for epochs 1..500. The total loss for a chunk is
`recon + quant + w * L_graph`; the chunk loss is divided by the number of item chunks per epoch exactly as
the baseline divides its four-rank mean.

## 4. Fixed protocol

- Formal four-rank DDP (`world_size=4`, one 4096-item batch per rank, global 16,384), seed 42,
  1000 epochs, no early stop. A one-card host may use the declared single-card branch; it is
  recorded as a layout diagnostic and is not the formal four-card evidence.
- `BATCH_SIZE_PER_RANK = 4096`; the item batch is the same 9,922 deduplicated training items.
- Three codebooks of 256 codes, dimension 32, `vq_type="vq"`, beta 0.25, Sinkhorn only on the last level
  (`sk_epsilon=0.003`, `sk_iters=50`); L1/L2 argmin; public hard assignment and SID export unchanged.
- KMeans codebook initialization uses `random_state=42` explicitly (issue requirement).
- The head is training-only; export uses `raw_module.get_indices(all_embeddings, infer_use_sk=False)` and the
  existing four-token collision extension. The head is not in the saved checkpoint and not read by Stage3.
- Stage3 is the frozen 2018 protocol (150 epochs, seed 42, beam 20) and is not modified.

## 5. Paper / reference comparison

The mechanism is a spectral graph-diffusion coordinate target, not one of the ten tokenizer papers in #354.
The closest published operators are Gasteiger et al., *Predict then Propagate* (NeurIPS 2019), Eq. (1)
`S = sum_k theta_k T^k`, and the graph-diffusion-geometry construction of Klicpera et al. (ICLR 2019).
This issue pre-registers the finite two-step `S + 0.5 S^2` with diagonal removal and a 32-dimensional
truncated SVD; it does not claim the general diffusion series. There is no official implementation of this
exact adaptation. The readout is a plain linear probe; it is intentionally not an autoencoder or a second
network.

## 6. Known-answer fixtures

Small graph `0-1-2-3`, unit weights: `d = [1,2,2,1]`, `S_01 = 0.7071067811865476`,
`S_12 = 0.5`, `G_01 = 0.7071067811865476`, `G_02 = 0.1767766952966369`, `G_13 = 0.1767766952966369`,
`G_12 = 0.5`, `G_03 = 0`. The one-step `G_01` equals `S_01` because there is no non-backtracking two-hop
path between 0 and 1 in this graph; adding the edge `0-3` changes `G_03`, `G_02` and the row geometry while
the anchor's one-step relation to 1 remains the `S` entry.

Diagonal SVD fixture: `G = diag(4,3,2,1)`, `k=2`, seed 42; the selected coordinates are
`[4,0], [0,3], [0,0], [0,0]` up to the sign rule. Repeated-root fixture `diag(4,4,1)` compares the
projector/subspace, not the two columns.

Huber fixture: `diff = [0.5, 1.0, 1.5]` -> `[0.125, 0.5, 1.0]`; mean `= 0.5416666666666666`.

The candidate tree contains the runtime loader/loss (`graphcoord.py`) and its tests; the one-time builder is
`results/research/issue378/build_graph_coords.py`. The tree consumes the frozen coordinate vector at training
time and does not construct or read an adjacency; that is why `check_behavior_graph` is NOT_APPLICABLE.
The obsolete behaviour-contrastive source (`curvature_pairs.py`, `model/r48k_geometry.py`) and its tests were
removed with the replaced term, so no test targets a deleted function.

## 7. Required tests

1. `tests/test_graphcoord_known.py` — hand-computed G entries, one-step/two-hop, deterministic SVD,
   standardization, top-level target row-wise recomputation.
2. `tests/test_graphcoord_grad.py` — hard-quantized identity, head and encoder nonzero finite gradients,
   isolated-only zero gradient, aux-off equality.
3. `tests/test_graphcoord_mutation.py` — at least five injected defects, each caught by a named assertion.
4. `graphcoord_reference.py` + `tests/test_reference.py` — independent dense NumPy SVD / explicit Huber
   implementation on the small graph, compared by subspace and distances.
5. `MODULE_CHECKS.json` — real model, real target, real batch; per-module forward/gradient/parameter checks.
