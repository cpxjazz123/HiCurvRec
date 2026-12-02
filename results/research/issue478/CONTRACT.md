# Issue #478 contract

- Mode: `FROZEN`. The Issue is a code-acceptance repair of #476: no analysis,
  training, Stage2/Stage3, replay or report execution.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphcut2_rq`, baseline-derived; only
  the L2 initialization path changes.
- Queue: the candidate remains queued; no training is started.

## Fallback rule

For every `eligible` L2 code:

1. Try the frozen induced-graph normalized cut (#476).
2. If the induced graph has **zero edges** (or fewer than two nodes), run
   `KMeans(n_clusters=2, n_init=10, random_state=42)` on that code's member L2
   residuals. Replace the center with the two side means.
3. The receipt marks `partition_mode="structureless_kmeans"` and
   `projected_edge_density=0.0`.
4. Only codes with fewer than two members, or a coincident/empty side, remain
   skipped; all such reasons are recorded.

The structural conservation rule is unchanged: un-split code pairs are merged
by graph cross-edge density `x(p,q)` (highest first, disjoint), never by
encoding distance, until exactly 256 centers remain. Split codes are never
merged.

## Coverage receipt

The receipt contains:

- `partition_coverage.eligible` and `eligible_members`;
- `partition_coverage.fiedler` and `fiedler_members`;
- `partition_coverage.structureless_kmeans` and `structureless_members`;
- `partition_coverage.skipped` and `skipped_members`;
- `partition_coverage.sum` and `member_sum`, which must equal the eligible
  counts.

## Data identity

- graph: `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b`
- item ids: `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d`
- train: `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`

## Falsifiable checks

- A no-internal-edge, high-hetero L2 code must use
  `structureless_kmeans`; a same-size code with internal edges stays on the
  graph branch.
- `fiedler + structureless + skipped = eligible`.
- The structureless branch is deterministic across two runs.
- L1 initialization remains bitwise baseline; L2 is the only modified initial
  level. L3 follows the baseline initializer on the resulting L2 residual.
- Zero-overload path returns baseline centers; loss/quant/coordinate/gradient
  equal baseline; four-rank DDP passes.
- Future criteria: `er=pos/neg` (`p_share_neg` not above 0.0067), L2 margin and
  per-level zero-hit shares (R2 163: 44.0%/33.2%/36.0%), plus parent-span.
  L2 zero-hit share must fall; not evaluated here.
