# Issue #290 §2 — the pre-registered curvature study

## The question

Does the **sectional curvature** (assets/manifest issue-248 v4, GraphMoRE arXiv 2412.11085v1 Eq. A.1)
distinguish a stronger behavioural association among candidates that are otherwise comparable
(same graph relation, degree bucket, common-neighbour count, directed pattern)?

## The isolation (no leakage)

The training rows are temporally ordered inside each user. For every user the transition list
`(seen_history[-1] -> target)` is split at 50 %: the **early half builds the graph and the
curvature**, the **late half supplies the behaviour label**. The curvature never sees the late edges,
so a positive result is not the curvature of the tested edges.

## The design (pre-registered, before looking at any result)

* Graph `G_early`: the undirected projection of the early transitions' `(source, target)` edges;
  the item set = the items appearing in the early half.
* Candidate pairs: `(s, c)` with `c ∈ N_{G_early}(s)` (graph distance 1) and at least one common
  neighbour in `G_early` (CN ≥ 1, so the sectional curvature is defined).
* Label: **strong** = the pair appears as a late-half transition; **weak** = a neighbour pair that
  never appears late. The weak partner is matched exactly on (the degree bucket of `s` at the
  quartiles of `G_early`, the CN bucket {1, 2, 3+}, the directed pattern of `(s, c)` in the early
  directed transitions: `both`, `s->c`, `c->s`, `none`).
* The curvature: `kappa(m; s, c)` = the GraphMoRE formula over `G_early`,
  `mean_{a in R(m)} [g(a,m)^2 + g(s,c)^2/4 - (g(a,s)^2 + g(a,c)^2)/2]`, `g` the unweighted shortest
  path on `G_early`, `R(m)` the centre's whole component (unreachable excluded); the pair value =
  the mean over the common centres `m ∈ N(s) ∩ N(c)`.
* The statistic: within each (degree bucket, CN bucket, directed pattern) cell, the AUC of the pair
  curvature for strong-vs-weak, aggregated over the cells with equal weights; the 95 % bootstrap CI
  (the pairs resampled within the cells); the coverage (the fraction of strong pairs with a defined
  curvature) and the fallback count.
* The decision rule (fixed now): **the screening direction per directed pattern** is "higher
  curvature ⇒ stronger" iff the cell-aggregated AUC > 0.5 with the bootstrap CI lower bound > 0.5;
  "lower curvature ⇒ stronger" iff the AUC < 0.5 with the upper bound < 0.5; otherwise the direction
  is `NONE` for that pattern and the sampler keeps the original pair for it. No claim of an
  independent contribution without this CI evidence; the curvature is used **only** in the sampling
  and never enters the loss, weights, margin, distances, code selection or embedding inputs.
