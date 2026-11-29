## #302 — acceptance frozen; two arms over the missed-positive pool (co-occurrence vs curvature order)

Acceptance S1–S3 and the pre-registered rules in `results/research/issue302/RUN_LOG.md`; body sha
`7c5a31abc394076d`.

Pool = the training-graph positive edges whose endpoints' L1 prefixes differ under the frozen B SID
(`5d232671…`). Both arms reuse the #300 branch (own sampler/denominator; K=4; the shared extra
negatives; the #300 coefficient/init/seed/data order). The only difference is the extra-positive
order inside the matched stratum: the co-occurrence count vs the conditional BFS curvature
percentile (HIGHER). The primary comparison is P with the paired CI lower bound > 0 and N/C not
risen; the frozen-B missed-retention repair rate is reported as a diagnostic (training vs
independent validation edges separately).
