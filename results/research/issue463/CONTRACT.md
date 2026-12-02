# Issue #463 contract

- Mode: `FROZEN`. The Issue explicitly limits the work to one mechanism and
  code acceptance: "本 Issue 只规定一个机制的实现范围与代码验收，不布置分析、
  训练或报告任务."
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphasym_rq`, copied file-by-file from
  `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` at baseline commit
  `4011972abcdf367763afd372256de036cbe030a1`.
- Mechanism: only the L1 hard-assignment cost receives an item-by-code term
  derived from directed transition asymmetry; `eta = 0.01`.
- Preserve: GraphCoord encoder/decoder, 32-d readout, `.02` ramp from epoch
  500, Huber delta 1, L2/L3 assignment rules, L3 Sinkhorn
  (`epsilon=0.003`, `iterations=50`, `argmax(q)`), budgets `[256,256,256,1]`,
  collision extension and export semantics.
- Forbidden: baseline/assets edits, training, Stage2/Stage3 dispatch, replay,
  new hyperparameters/seeds, and new public infrastructure.

## Signal and mechanism

Forward rows are sources; reverse rows are destinations:

```text
out(u)  = nnz(forward[u])
in(u)   = nnz(reverse[u])
asym(u) = (out(u) - in(u)) / (out(u) + in(u))   if out+in > 0
valid(u)= out(u) + in(u) >= 2
```

The hard L1 rule remains `argmin(cost)`. A no-grad public Sinkhorn pass over the
L1 distance matrix supplies only the statistics:

```text
pi[i,k]    = Sinkhorn(center_distance(L1_distance))    # no_grad
mass_k     = sum_i pi[i,k] * valid(i)
asymbar_k  = sum_i pi[i,k] * asym(i) * valid(i) / mass_k   if mass_k > 0 else 0
bias[i,k]  = eta * (asym(i) - asymbar_k)^2 * valid(i)
cost_L1   += bias
```

`mass_k = 0` contributes a finite zero; `valid(i) = 0` contributes zero. The
bias is detached. L2/L3 costs have no new term. Before export the prior is
cleared; only the baseline hard rule produces the SID, and export statistics
are asserted against the exported tokens before any checkpoint/SID write.

## Data identity

- `assets/behavior_graph_2018/forward.npz`:
  `775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc`
- `reverse.npz`:
  `686feaf9df3893aae9147e6a14de9ba0a19f65d4e278548dce6c3b872ef3e2af`
- `item_ids.npy`:
  `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d`
- `metadata.json`:
  `7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2`
- `results/stage0_build_parquet_2018/train.parquet`:
  `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`

Only the frozen training graph is read. Validation/test interactions are not
used.

## Falsifiable predictions

1. Known directed graphs: chain A→B→C gives asym `[+1, 0, -1]` with the
   endpoints masked; a bidirectional pair gives `[0, 0]`; isolated nodes are
   masked.
2. The signal is not a popularity proxy: within-degree buckets have non-zero
   asym variance, `asym` has near-zero Spearman with `out+in`, and the
   direction-permutation control changes the role sequence.
3. `eta=0` is bitwise baseline for L1 cost, all three tokens and extended SID.
4. `eta=0.01` changes at least one L1 hard token on a deterministic batch with
   finite encoder and L1-codebook gradients; on a batch where no downstream
   hard boundary is crossed, L2/L3 tokens remain equal.
5. Masked rows and zero-mass codes produce no NaN; four-rank DDP completes.
6. Export statistics describe the cleared path, while `biased_*` fields keep
   the mechanism-period values separately.

## Structure ER reporting contract (no training here)

The mechanism-level acceptance metric is
`er = p_share_pos / p_share_neg` with the existing frozen definition in
`tools/issue252/layer_metrics.py::validation_metrics`:
`l1_positive_hit_rate` over recommendation examples and
`l1_negative_hit_probability` from exact uniform catalogue negatives. The
GraphCoord 2018 reference is `pos=0.1012`, `neg=0.0067`, `er=15.07`; a future
training run must report all three and require `p_share_neg` not to rise. This
Issue does not execute that run and does not read Stage3 scores.

## Acceptance boundary

The Issue's literal "L2/L3 token unchanged on that batch" is checked on a
deterministic constructed batch (`seed=1306`, `eta=0.01`) where only L1 changes
and no downstream hard boundary is crossed. The mechanism has no L2/L3 cost
term; a general L1 token change can still alter the residual and therefore
later tokens. That residual cascade is outside this code-acceptance claim and
is not used to assert universal invariance.
