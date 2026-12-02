# Issue #467 contract

- Mode: `FROZEN`. The Issue assigns one mechanism and code acceptance only:
  "本 Issue 只规定一个机制的实现范围与代码验收，不布置分析、训练或报告任务."
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphprom_rq`, copied file-by-file from
  `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`.
- Mechanism: only the L3 hard-assignment cost receives an item×code
  `eta*(prom_i - prombar_k)^2` term; `eta=0.01`. L1/L2 argmin and L3's public
  Sinkhorn/argmax rule, losses, gradients and export are otherwise baseline.
- Queue: no candidate is trained here; only one candidate may train at a time
  and the existing five graph candidates remain queued.
- Forbidden: baseline/assets edits, training, Stage2/Stage3 dispatch, replay,
  new loss, L1/L2 structure terms, positive/negative pairs, InfoNCE.

## Signal

```text
prom(u) = |{v in N(u) : deg(v) < deg(u)}| / deg(u)
valid(u) = deg(u) >= 2
```

`deg` is the row degree of the hash-bound frozen undirected 2018 training graph.
Invalid rows are masked and do not enter quantiles, statistics, bias, or
normalization. L3 keeps its `epsilon=0.003`, `iterations=50`, `argmax(q)` rule.
A no-grad Sinkhorn pass over the same L3 distance matrix supplies:

```text
pi[i,k]   = Sinkhorn(center_distance(L3 distance))    # no_grad
mass_k    = sum_i pi[i,k] * valid(i)
prombar_k = sum_i pi[i,k] * prom(i) * valid(i) / mass_k   if mass_k > 0 else 0
bias[i,k] = eta * (prom(i) - prombar_k)^2 * valid(i)
cost_L3  += bias
```

`mass_k=0` and invalid rows contribute finite zero. The prior is cleared before
unbiased SID export; checkpoint/summary/export statistics use export-period
values and `biased_*` fields remain separate.

## Data identity

- `assets/behavior_graph_2018/undirected.npz`:
  `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b`
- `item_ids.npy`:
  `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d`
- `results/stage0_build_parquet_2018/train.parquet`:
  `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`

## Falsifiable predictions

1. K1,3 center `prom=1`, leaves masked/0; K4 all `prom=0`; equal-degree
   neighbours give 0; `deg<2` masked.
2. Prominence is distinct from degree, tau and truss by Spearman/within-degree
   variance; degree-label permutation changes it.
3. `eta=0` is bitwise baseline for L3 cost, all tokens and extended SID.
4. `eta=0.01` changes at least one L3 hard token with finite encoder and L3
   codebook gradients; L1/L2 tokens remain equal on the constructed batch.
5. Masked rows and `mass_k=0` codes create no NaN; four-rank DDP completes.
6. Export describes the cleared path; `biased_*` is a separate namespace.

## Structural reporting

Future execution uses `tools/issue252/layer_metrics.py::validation_metrics`:
`er = l1_positive_hit_rate / l1_negative_hit_probability`, baseline
`pos=0.1012`, `neg=0.0067`, `er=15.07`, with `p_share_neg` not rising. It must
also report conditional L3 survival given L1+L2 survival (R2 163
`3308/4346=0.7612`, R2 123 `3307/4302=0.7687`) and the L3 local-rank
distribution. This Issue does not execute that evaluation.
