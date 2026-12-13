# Issue #1147 contract - signed F_orth Borda rerank (inference only)

**INFRA_MODE = FROZEN.** This issue only adds scripts/tests/evidence under
`results/research/issue1147/`. It does not modify training, SID, target, graph,
or the Stage3/Stage2 framework. No Stage2/Stage3/Stage4/R2/replay/tuning.

## Fixed inputs (reuse, do not re-export)

| item | value |
|---|---|
| candidate dump | `results/research/issue1146/export/candidate_dump.jsonl` |
| dump SHA-256 | `8f475f4aff3f22e05ab5be01dad71dc4f6a11d9cc8ea2b24495d3bd4e2f1fb71` |
| graph | `assets/behavior_graph_2018/forward.npz` |
| graph SHA-256 | `775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc` |
| Phase 1 checkpoint | `e9d01a7f...` |
| Phase 1 SID | `221404d6...` |
| queries | 24,772 |
| Phase 1 no-rerank hits@10 | 2,136 |

The dump has 20 slots per query. A slot with `score=null` is a deterministic
fallback filler, not a beam candidate. Real beam slots are exactly those with a
non-null score.

## Candidate set and rank semantics

- Only the existing 20 slots are reranked; no candidate is added, removed, or
  re-scored by the Stage3 model.
- Real beam slots stay in their dump order as `retrieval_rank = 0..k-1`.
- Fallback slots are pinned after all real beam slots in their original order.
  They never receive a curvature prior and cannot be promoted by this mechanism.

## Signed F_orth prior

On the frozen forward graph `B`, form the reciprocal binary graph:

```text
A      = B ⊙ B^T                  (symmetric, zero diagonal)
d_i    = sum_j A_ij
T_ij   = (A A)_ij                 for an undirected edge {i,j}
F_ij   = 4 - d_i - d_j + 3 T_ij
F_orth = F_ij - mean{F : (min(d_i,d_j), max(d_i,d_j)) identical}
```

`F_orth` is computed once from the 3,578 reciprocal edges and is fixed for both
the observed and control runs. For a real candidate `j` of query `q`:

```text
prior(q,j) = F_orth(q,j)   if A_qj = 1
prior(q,j) = neutral       otherwise
```

The 438,994 non-edge real candidate pairs are neutral. The implementation must
record this count; it must not replace missing edges with a fabricated degree
proxy.

## Borda combination (frozen before execution)

For each query, let `m` be the number of real candidates with an edge. For
`m >= 1`, sort those candidates by `(-F_orth, item_id)` ascending (descending
signed curvature, ties by item id) and assign centered Borda ranks:

```text
rank r = 0, 1, ..., m-1
borda = r - (m-1)/2
```

Non-edge real candidates have `borda = 0` (neutral). Fallback slots are pinned
after real slots and have no Borda term. The final ordering is the ascending
tuple:

```text
(final = retrieval_rank + borda, retrieval_rank, item_id)
```

The centered Borda is deliberate: a positive `F_orth` edge promotes a candidate,
a negative edge demotes it, and a query with no edge candidates is **bitwise
order-identical to no rerank**. `m=1` has no effect.

## Controls

- Baseline: no rerank, hits@10 = 2,136.
- Control: degree-matched permutation of `F_orth` within the same
  `(min d_i, max d_j)` degree stratum. Fixed seeds `(42,43,44)` × 200
  permutations = 600; the same Borda solver is applied to each permutation.
- `p = (1 + #{control hits >= observed hits}) / (1 + 600)`.
- `margin = observed hits - max(control hits)`.

## Acceptance gates (all required)

1. observed hits@10 > 2,136;
2. margin >= 8;
3. pooled p < 0.05.

If any gate fails: `RETRIEVAL_CURVATURE_CLOSED`; do not tune, do not run another
seed, do not re-export or select a different dump. This issue is a single
pre-registered comparison.

## Evidence

`results/research/issue1147/` must contain the observed/control JSON, a
per-row checksum, a reference implementation, known-answer and mutation tests,
and `VERDICT.md` with the three gates. Headline hits must be recomputable from
the frozen dump and graph by the delivered script.
