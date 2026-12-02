# Issue #466 contract

- Mode: `FROZEN`. The Issue explicitly limits the work to one mechanism and
  code acceptance: "本 Issue 只规定一个机制的实现范围与代码验收，不布置分析、
  训练或报告任务."
- Queue: `graphtri_rq`, `graphcore_rq`, `graphasym_rq` and `graphdisp_rq` are
  implemented but have no Stage2. This candidate is not trained by this Issue
  and must not run concurrently with them.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphtruss_rq`, copied file-by-file from
  `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`.
- Mechanism: only the L2 hard-assignment cost gets an item×code
  `eta*(truss_i - trussbar_k)^2` term; `eta=0.01`. L1 argmin, L3 Sinkhorn and the
  loss/gradient path remain baseline.
- Forbidden: baseline/assets edits, training, Stage2/Stage3 dispatch, replay,
  new loss, L1/L3 structure terms, positive/negative pairs, InfoNCE.

## Signal

```text
support(u,v) = |N(u) ∩ N(v)|
maxsup(u)    = max_{v in N(u)} support(u,v)
truss(u)     = maxsup(u) / max(1, deg(u) - 1)
valid(u)     = deg(u) >= 2
```

`support` is computed from the hash-bound frozen undirected 2018 training
graph. `deg<2` is masked and does not enter quantiles, statistics, bias, or
normalization. The L2 hard rule remains `argmin`; a no-grad public Sinkhorn pass
over the L2 distance matrix supplies only:

```text
pi[i,k]    = Sinkhorn(center_distance(L2 distance))    # no_grad
mass_k     = sum_i pi[i,k] * valid(i)
trussbar_k = sum_i pi[i,k] * truss(i) * valid(i) / mass_k   if mass_k > 0 else 0
bias[i,k]  = eta * (truss(i) - trussbar_k)^2 * valid(i)
cost_L2   += bias
```

The bias is detached; `mass_k=0` and invalid rows contribute finite zero.
Before export the prior is cleared, the public hard assignment produces the SID,
and export statistics are asserted before any checkpoint/SID write.

## Data identity

- `assets/behavior_graph_2018/undirected.npz`:
  `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b`
- `item_ids.npy`:
  `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d`
- `results/stage0_build_parquet_2018/train.parquet`:
  `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`

Only frozen training data is read; validation/test interactions do not
participate.

## Falsifiable predictions

1. K4 every vertex has `truss=1`; K1,3 center has `maxsup=0` and `truss=0`;
   a triangle vertex with an external leaf has `0<truss<1`; `deg<2` is masked.
2. `truss` is not the same quantity as `tau`: their Spearman is below 1;
   `truss` also has non-zero within-degree variance. The edge-support multiset
   permutation changes the role.
3. `eta=0` is bitwise baseline for L2 cost, all three tokens and extended SID.
4. `eta=0.01` changes at least one L2 hard token with finite encoder and
   L2-codebook gradients; L1/L3 tokens remain baseline on a constructed batch.
5. Masked rows and `mass_k=0` codes create no NaN; four-rank DDP completes.
6. Export statistics describe the cleared path; `biased_*` fields retain the
   mechanism-period values separately.

## Structure ER / L2 rank reporting

Future execution must use the frozen `tools/issue252/layer_metrics.py`
`validation_metrics` definition:
`er = l1_positive_hit_rate / l1_negative_hit_probability`. The GraphCoord
baseline is `pos=0.1012`, `neg=0.0067`, `er=15.07`; `p_share_neg` must not rise.
It must also report the L1 true-code mean rank, `rank<20` share, second-place
margin distribution, and the L2 local-rank distribution under the same
definition as the baseline. This Issue does not execute that evaluation.
