# Issue #311 — VERDICT

## Verification

Seven protocol-comparable 2018 models, same 24,772 test rows; each decode trace identity verified
(SID sha256, R@10 == test_final, rank mismatches 0): base, rq, beh/2ad97bf6, beh/dcb68899 (top),
rgeo, brM2, brLH. All traces produced by `issue139/decode_trace.py` (read-only replay).

## Per-model stage table (same rows; beam 20)

| model | R@10 | L1 rank median | step1 loss | survived all | cond L2 ret. | cond L3 ret. | hit\|SID-in-final | forced-L1 hit | Stage2 P | Stage2 L2 ret. |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.084491 | 25 | 0.5589 | 0.1033 | 0.3151 | 0.7915 | 0.8179 | 0.4736 | 0.0922 | 0.0359 |
| rq | 0.081665 | 40 | 0.6339 | 0.1004 | 0.3431 | 0.8406 | 0.8134 | **0.5410** | 0.1275 | 0.0542 |
| beh/2ad97bf6 | 0.077184 | 19 | 0.4956 | 0.0941 | 0.3028 | 0.6892 | 0.8206 | 0.3747 | 0.1795 | 0.0672 |
| **beh/dcb68899** | **0.103585** | **18** | **0.4891** | **0.1247** | 0.3399 | 0.7687 | **0.8310** | 0.4924 | 0.1534 | 0.0582 |
| rgeo | 0.080656 | 31 | 0.5861 | 0.0981 | 0.3250 | 0.7726 | 0.8226 | 0.4816 | 0.1533 | 0.0591 |
| brM2 | 0.080817 | 27 | 0.5689 | 0.0981 | 0.3162 | 0.7726 | 0.8242 | 0.4683 | 0.1528 | 0.0589 |
| brLH | 0.078274 | 29 | 0.5754 | 0.0945 | 0.3064 | 0.7602 | 0.8283 | 0.4568 | 0.1580 | 0.0598 |

Paired vs the top model (user-level bootstrap, 2,000 draws): ΔR@10 = +0.0191 (base) … +0.0264
(beh/2ad), all CIs above 0; Δstep1 near-equal for beh/2ad (−0.0064) but large for the others
(−0.07…−0.14); **Δforced-L1 hit is negative for rq (−0.0486)** and large positive for beh/2ad
(+0.1177).

## Cross-model facts

1. **Every model loses the true L1 at step 1 for 49–63 % of samples** — the dominant failure
   stage — yet the *stage-level* metrics barely rank the models: Spearman(R@10) of step1 loss =
   −0.214 and of L1 rank median = −0.214 (n.s., n=7).
2. **The later-stage quality correlates with R@10**: forced-L1 hit rate ρ = +0.750 (p = 0.052;
   +0.714 without the top model). Models with similar step1 (beh/2ad 0.4956 vs dcb 0.4891) differ
   widely in forced-L1 (0.3747 vs 0.4924) and in R@10.
3. **Conditional L2 retention is the largest conditional loss** — only 30–34 % of L1-surviving
   samples keep the true L2; then L3 conditional 0.69–0.84, final merge ≈ 0.93–0.96.
4. **The SID-layer metrics anti-rank R@10**: Stage2 P and L2 retention ρ = −0.643/−0.893 over the
   seven, and **ρ = −1.0 (p = 0.000) each when the top model is removed** — the inverse relation is
   not driven by one model.
5. In the #309 neither-shared subset (n = 20,540): dcb R@10 0.0595, L1-in-beam 0.4394, forced-L1
   0.4837; brLH 0.0389 / 0.3533 / 0.4482 — the same stage pattern repeats on the bulk class.

## Next mechanism's decoding bottleneck (evidence boundary)

* The largest recoverable mass is **after the true L1**: conditional L2 retention ~0.31, and the
  forced-L1 ceiling 0.37–0.54 — i.e., even with a perfect first token, half the samples never reach
  the item. A mechanism aimed at the L1→L2 transition / prefix-consistent decoding has more head-
  room than one aimed at the first token.
* Boundaries: observational, 7 models, one dataset; the traces record where the true prefix leaves
  the beam, not why the scores differ; no curvature attribution is possible, and the models differ
  in branch mechanism, codebooks and training.

## Artifacts

`ANALYSIS_311.json`, `analysis_311.py`; per-model `decode_trace.npz` in each generation directory
(identity + summary embedded), now part of the five-piece archive rule.
