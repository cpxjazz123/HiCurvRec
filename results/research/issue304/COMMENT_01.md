## #304 — acceptance frozen; two arms inside the frozen L1 difficulty strata

Acceptance U1–U4 and the pre-registered rules in `results/research/issue304/RUN_LOG.md`; body sha
`7c74a79a6f57ea81`.

The difficulty = 1 − Σ_codes min(p_i, p_j) from the frozen B checkpoint's L1 soft assignments
(temperature = the median nearest-code squared distance on the training items, frozen); the
candidates' terciles are the strata. The two arms share the strata, the pool, the per-stratum budget
(K = 4 round-robin) and the extra negatives; only the in-stratum order differs (co-occurrence count
vs the conditional BFS curvature, HIGHER). Primary: overall P with the paired CI lower > 0 and N/C
not risen; the per-stratum repair rates, the broken-L1-share and the reconciliation are reported as
diagnostics.
