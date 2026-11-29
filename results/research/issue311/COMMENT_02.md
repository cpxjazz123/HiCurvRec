## #311 — result: every model fails at step 1 most often, but R@10 is ranked by the *later* stages

Seven protocol-comparable models, same 24,772 rows; traces verified (SID sha, R@10, 0 mismatches):

| model | R@10 | L1 rank med | step1 loss | survived | cond L2 ret. | cond L3 ret. | hit\|SID | forced-L1 |
|---|---|---|---|---|---|---|---|---|
| base | 0.084491 | 25 | 0.5589 | 0.1033 | 0.3151 | 0.7915 | 0.8179 | 0.4736 |
| rq | 0.081665 | 40 | 0.6339 | 0.1004 | 0.3431 | 0.8406 | 0.8134 | **0.5410** |
| beh/2ad | 0.077184 | 19 | 0.4956 | 0.0941 | 0.3028 | 0.6892 | 0.8206 | 0.3747 |
| **dcb** | **0.103585** | **18** | **0.4891** | **0.1247** | 0.3399 | 0.7687 | **0.8310** | 0.4924 |
| rgeo | 0.080656 | 31 | 0.5861 | 0.0981 | 0.3250 | 0.7726 | 0.8226 | 0.4816 |
| brM2 | 0.080817 | 27 | 0.5689 | 0.0981 | 0.3162 | 0.7726 | 0.8242 | 0.4683 |
| brLH | 0.078274 | 29 | 0.5754 | 0.0945 | 0.3064 | 0.7602 | 0.8283 | 0.4568 |

* Step-1 L1 loss (49–63 %) is the dominant stage for all, but does **not** rank R@10
  (ρ = −0.214, n.s.); the **forced-L1 hit rate does** (ρ = +0.750, p = 0.052; +0.714 without dcb).
  beh/2ad and dcb have nearly equal step1 (0.4956 vs 0.4891) yet differ hugely in forced-L1
  (0.3747 vs 0.4924) and R@10.
* Conditional L2 retention is the largest conditional loss (0.30–0.34 of L1-survivors).
* Stage2 P and L2 retention anti-rank R@10: ρ = −0.643 / −0.893 over 7; **−1.0 each without the top
  model** — the inverse relation is not a single-model artifact.
* Paired vs dcb (user bootstrap): ΔR@10 all CIs > 0; Δstep1 −0.006…−0.145; Δforced negative for rq
  only (−0.0486).
* #309 neither-shared subset repeats the pattern (dcb 0.0595/0.4394/0.4837; brLH
  0.0389/0.3533/0.4482).

**Next mechanism's bottleneck**: the largest recoverable mass is after the true L1 (conditional L2
retention ~0.31; forced-L1 ceiling 0.37–0.54) — target the L1→L2 transition / prefix-consistent
decoding rather than the first token. Observational, 7 models, one dataset; no curvature
attribution. Evidence: `results/research/issue311/{ANALYSIS_311.json,analysis_311.py,VERDICT.md}`.
