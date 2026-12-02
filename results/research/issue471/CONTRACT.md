# Issue #471 contract

- Mode: `FROZEN`. The Issue limits work to one mechanism and code acceptance:
  "本 Issue 只规定一个机制的实现范围与代码验收，不布置分析、训练或报告任务."
- Queue: `graphtri` → `graphcore` → `graphasym` → `graphdisp` → `graphtruss` →
  `graphprom` → this Issue. Those six candidates have no Stage2 here; this
  Issue must not train concurrently with them.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphcut_rq`, copied file-by-file from
  `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` at the recorded baseline
  commit. The only mechanism change is the first-level L1 codebook
  initialization.

## Signal and split

For the hash-bound frozen 2018 training undirected graph, the first baseline
`KMeans(n_clusters=256, n_init="auto", random_state=42)` gives members `M_k`.
The overload threshold is

```text
T = ceil(train_items / 256 * 4) = 155 for the current 9,892 training items.
```

For each |M_k| >= T:

1. Build the induced subgraph `G[M_k]` with unit edges.
2. If it has fewer than `|M_k|/4` edges, or fewer than two nodes, leave the
   original center and record the reason.
3. Otherwise use the normalized Laplacian `I - D^-1/2 A D^-1/2` and its second
   eigenvector. On a connected subgraph the median split is taken; when the
   induced subgraph is disconnected, the connected-component cut (zero ncut) is
   used, with components assigned by size and node id. With one nontrivial
   component, its Fiedler vector is used and the remaining isolated/small
   components are assigned deterministically by item id. The receipt records
   `partition_mode`, component count and every side.
4. New centers are the means of the two encoded member sets ("member residual
   means" relative to the original KMeans center). The original center is
   replaced by the two split centers.

To preserve the required total of 256 when splits add centers, the closest pair
of **unsplit** centers is merged (weighted by member count); split centers are
never merged with each other. The merge is deterministic and recorded in
`merged`. Ties use center index. A coincident split pair is rejected and the
original center is kept (`fallback`), also recorded. Final centers are checked
for uniqueness.

## Frozen order

- Baseline KMeans `random_state=42`; Fiedler dense path for subgraphs <=512
  nodes, deterministic sparse `v0` otherwise.
- Only L1 initialization changes. L2/L3 initializers, encoder/decoder, losses,
  gradients, assignment rules, SID code length/budgets, collision extension and
  export stay baseline.
- `graphcut_init.json` in the result directory records graph/train/item hashes,
  threshold, overloaded codes, split/degenerate/merge/fallback counts, side
  sizes/internal/cross edges/ncut, center count, center SHA-256 and encoder
  state SHA-256.
- Training loss, quantization loss, coordinate readout and gradient norms must
  be identical to the baseline path for equivalent initialization; the
  initializer adds no loss term or assignment bias.
- No baseline/assets/public-Infra edits; no Stage2/Stage3, replay or SID export.

## Data identity

- `assets/behavior_graph_2018/undirected.npz`:
  `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b`
- `assets/behavior_graph_2018/item_ids.npy`:
  `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d`
- `results/stage0_build_parquet_2018/train.parquet`:
  `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`

## Structure reporting contract

Future execution, not this Issue, must report
`er = l1_positive_hit_rate / l1_negative_hit_probability` using the frozen
`tools/issue252/layer_metrics.py` definition. GraphCoord baseline:
`pos=0.1012`, `neg=0.0067`, `er=15.07`; `p_share_neg` must not rise. It must
also report true-L1 mean rank, `rank<20` share, margin-to-second distribution,
and exported SID L1 code row counts against R2 163 (`max 1,362`, `248/256`
used). No such execution is claimed here.

## Falsifiable predictions

1. The K5+K5 one-bridge graph splits as 5+5 with cross edge 1 and ncut `2/21`;
   a degree-median split would cut inside a clique.
2. The star+isolated graph assigns the isolate deterministically and records it.
3. Two identical runs are bitwise equal; threshold above every cluster size
   returns the baseline KMeans centers bitwise.
4. The candidate loss, quantization loss, coordinate readout and gradient norms
   equal the baseline for equivalent initialization.
5. Final center count is exactly 256, with no duplicate centers, even when
   three overloaded codes split (real evidence: 3 splits, 3 deterministic
   merges, 256 unique centers).
6. Four-rank DDP completes.
