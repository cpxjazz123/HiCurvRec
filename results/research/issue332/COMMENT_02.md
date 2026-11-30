## #332 — result: the weighted-curvature benefit reverses against a budget-matched random control

The random control starts from the #304 unweighted table; at the 925 weighted-changed slots a
random in-stratum candidate is drawn (fixed seed 20261130), so the arms differ only in whether the
replacement identity follows the weighted curvature. Quota: 880/925 (95.1 %), 45-slot gap recorded
before the downstream results; 114 stratum-exhaustion fallbacks.

| seed | weighted | random control | Δ (weighted − random) | 95 % CI | Holm p |
|---|---|---|---|---|---|
| 42 | 0.089496 | 0.080292 | **+0.009204** | [+0.006136, +0.012313] | 0.0 |
| 43 | 0.077507 | **0.100719** | **−0.023212** | [−0.026281, −0.020063] | 1.0 |

The directions **reject** across seeds; only seed 42 leads. Under the pre-registered rule ("if only
one seed leads, do not claim a robust curvature benefit") **no robust curvature-specific benefit is
established** — the curvature ordering is not reliably better than chance and can be worse. The
seed-43 random control (0.100719) is the best Stage3 result in the series (L1-in-beam 0.2775 vs
the weighted 0.2196); at seed 42 the weighted L1-in-beam 0.2471 vs random 0.2253 tracks the +0.0092.

Historical controls: seed 42 weighted vs unweighted +0.011747 / co-occurrence +0.013887; seed 43
+0.000444 / +0.000848 (n.s.). R2: r2:genrec/128/ (brR), 129/ (brR43), decode traces mismatches 0.
Evidence: `results/research/issue332/`.
