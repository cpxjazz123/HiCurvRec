# Issue #465 contract

- Mode: `FROZEN`. The Issue explicitly limits the work to one mechanism and
  code acceptance: "本 Issue 只规定一个机制的实现范围与代码验收，不布置分析、
  训练或报告任务."
- Queue declaration: `TIGER_2018_graphtri_rq`, `TIGER_2018_graphcore_rq` and
  `TIGER_2018_graphasym_rq` are implemented but have no Stage2. This candidate
  is not trained by this Issue and must not run concurrently with them.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphdisp_rq`, copied file-by-file from
  `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` at
  `eb618fcc0a3bb615437b0b4804f6022cab953b5f`.
- Mechanism: only the L1 codebook initialization changes. Neighbour-degree
  dispersion partitions valid training items into four quantile strata;
  256 centers are allocated by largest remainder and each stratum runs its own
  deterministic KMeans. L2/L3 initialization, losses, gradients and the entire
  training path remain the baseline code.
- Forbidden: baseline/assets edits, training, Stage2/Stage3 dispatch, replay,
  new loss, new assignment bias, new curves, positive/negative pairs, InfoNCE.

## Signal

For the frozen 2018 training undirected graph:

```text
nbr_deg(u) = { deg(v) : v in N(u) }
disp(u)    = std(nbr_deg(u)) / max(1, mean(nbr_deg(u)))
valid(u)   = deg(u) >= 2
```

`deg` is the row degree of the hash-bound undirected CSR. Invalid rows do not
enter quantiles, strata, normalization, or stratified KMeans. If all valid
`disp` values are equal, the code takes the explicit single-layer fallback and
runs the baseline KMeans over all training rows, including invalid rows, so the
zero-structure path is bitwise baseline.

## Stratified initialization

1. `boundaries = quantile(disp[valid_train], [0.25, 0.50, 0.75])`.
2. Assign valid training rows to layers with `digitize(... right=False)`.
3. `counts = bincount(layer[valid_train], minlength=4)`.
4. `quota = largest_remainder(counts, 256)` (stable tie order).
5. For each layer, run `KMeans(n_clusters=quota, n_init="auto",
   random_state=42)` on the encoded first-level input; if a layer has fewer
   samples than its quota, fill the remainder by deterministic sampling with
   replacement (`default_rng(42 + layer)`), recording the fallback count.
6. Concatenate layer centers in layer order as the L1 initial codebook. Initialize
   L2/L3 exactly as the baseline from the resulting residual.
7. Save `graphdisp_init.json` in the result directory with graph/train hashes,
   `disp` and mask hashes, boundaries, layer counts, quotas, actual centers,
   fallback counts, KMeans config and centers SHA-256. The checkpoint and
   summary repeat the mode/boundaries/quotas/counts/centers hash.

## Data identity

- `assets/behavior_graph_2018/undirected.npz`:
  `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b`
- `assets/behavior_graph_2018/item_ids.npy`:
  `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d`
- `results/stage0_build_parquet_2018/train.parquet`:
  `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`

Only the frozen training graph is read. Validation/test interactions do not
participate.

## Falsifiable predictions

1. K1,3 center has `disp=0`; a node with neighbour degrees `{1,5}` has
   `disp=2/3`; `deg<2` and isolated nodes are masked.
2. `disp` is not a pure popularity proxy: degree-bucket variance is non-zero;
   the local neighbour-label permutation leaves `disp` unchanged (multiset
   invariant), while the global degree-label permutation changes the values; a
   direct `deg` replacement produces a different four-layer assignment.
3. Two identical runs produce bitwise equal centers; constant `disp` falls back
   to the baseline KMeans path bit for bit.
4. The candidate's loss, quantization loss, coordinate loss and gradient norms
   equal the baseline path for equivalent initialization.
5. Four-rank DDP completes; no loss or assignment mechanism is introduced.

## Structure ER / first-layer margin reporting

Future execution must use the frozen `tools/issue252/layer_metrics.py`
`validation_metrics` definition:
`er = l1_positive_hit_rate / l1_negative_hit_probability`. The GraphCoord
baseline is `pos=0.1012`, `neg=0.0067`, `er=15.07`; `p_share_neg` must not rise.
It must also report the mean rank of the true L1 code among 256 codes, the
`rank<20` share, and the margin-to-second distribution under the same
definition as the baseline. This Issue does not execute that evaluation.
