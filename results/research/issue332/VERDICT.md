# Issue #332 — VERDICT

## Question

Is the weighted-curvature signal better than a **budget-matched random positive replacement**?
The random control starts from the #304 unweighted table; at the 925 slots where the weighted table
changed, a random in-stratum candidate is drawn (fixed seed 20261130, excluding the base), so the
treatment and control differ only in *whether the replacement identity follows the weighted
curvature*. Quotas: 880/925 genuine replacements (95.1 %; 114 stratum-exhaustion fallbacks, the
45-slot gap recorded before any downstream result). Two pre-registered Stage2 seeds: 42 and 43.

## Stage2

| arm | seed | L3 collision | SID sha16 |
|---|---|---|---|
| brR (random) | 42 | 0.043237 | 105bd9b27ce37168 |
| brR43 (random) | 43 | 0.053719 | 93014eef3a2660f4 |

P/N/C: recorded per SID in `STAGE2_RESULTS.json`.

## Stage3 (paired, same test users, n = 24,772)

| seed | weighted | random control | Δ (weighted − random) | 95 % CI | Holm p |
|---|---|---|---|---|---|
| 42 | 0.089496 | 0.080292 | **+0.009204** | [+0.006136, +0.012313] | **0.0** |
| 43 | 0.077507 | **0.100719** | **−0.023212** | [−0.026281, −0.020063] | 1.0 |

Historical controls (weighted vs unweighted / co-occurrence): seed 42 +0.011747 / +0.013887 (as
#330); seed 43 +0.000444 / +0.000848 (n.s., as #331).

## Layers

Seed 42: the weighted arm's L1-in-beam 0.2471 vs the random 0.2253 (+2.18 pp), full SID 0.0910 vs
0.0817, item top-10 0.0895 vs 0.0803 — the +0.0092 recall edge tracks the L1 survival gain, and
the curvature identity accounts for ~78 % of the #330 vs-S2 gain.

Seed 43: the random control beats the weighted signal (0.100719 vs 0.077507); its L1-in-beam
(0.2362) exceeds the weighted seed-43 arm (0.2196).

## Conclusion

The weighted curvature's benefit over a budget-matched random replacement **reverses across seeds**
(+0.0092 at seed 42, −0.0232 at seed 43). Under the pre-registered per-seed tests, only seed 42
leads; the rule "if only one seed leads, do not claim a robust curvature benefit" applies — **no
robust curvature-specific benefit is established**. The seed-43 outcome (the random control at
0.100719, the best Stage3 result in this series) shows the replacement's *identity-ordering rule*
interacts strongly with the SID/training dynamics; the curvature ordering is not reliably better
than chance, and can be worse.

## Limits

Two seeds, one run each; the random control's quota is 95.1 % (45-slot gap); the Stage3 seed is
protocol-fixed; the user intervals are within-seed, not cross-seed confidence; the weighted table
reuses the #291 proxy.

Artifacts: `STAGE2_RESULTS.json`, `STAGE3_RESULTS.json`, `EVAL_332.json`, `LAYERS_332*.json`,
`build_tables332.py`, `analysis_332.py`; R2 archives per arm.

## R2 archives (§6b)

r2:genrec/128/ (brR), r2:genrec/129/ (brR43); decode traces rank_mismatches = 0.
