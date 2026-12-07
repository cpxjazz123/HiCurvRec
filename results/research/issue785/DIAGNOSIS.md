# Issue #785 diagnosis — why v10's analytic kernel missed v5's target and what v11 changes

## Phenomenon

`#784` ran v10 on the clean frozen protocol and got `2,428 / 24,772` (`R@10 0.0980139`) against
the `2,451` gate, with a kernel field that already correlated `0.9878` with v5 but still differed
on `65.9%` of edges by >10% and `14.8%` on the enhance/damp sign. The target-coordinate
Procrustes residual against v5 was `0.385`.

## Competing hypotheses

- **H-A: the score composition is wrong.** v10 used signed block weights `w = c/Σ|c|` at weight
  `1.0`; v5 used unsigned `|c|/Σ|c|` at weight `0.2`. Measured on the frozen calibration:
  correlation of the score with the frozen transfer `y = ln K_v5 / g` is `0.99979` Pearson /
  `1.0` Spearman for the v5 composition and `0.99756` / `0.99248` for v10's. The signed 1.0
  term is what introduces the sign disagreement.
- **H-B: the amplitude map shape is wrong.** v10 pinned `m(0)=0` and used `τ=3`; the calibrated
  transfer spans `[-4.514, 0.505]` with median `-0.735` and a neutral crossing at the `92.7`
  percentile, which a map forced through `(0,0)` cannot represent (`FIT.json`).
- **H-C: single-seed noise.** Not testable (`§19g`), and the measured field divergence is far
  larger than the training variation; it cannot explain the deterministic map statistics.

## Measurements (`FIT.json`, `CANDIDATES.json`, 230,728 edges)

| map family | enhanced share | q50 | mean | >10% edge diff | sign agreement | Procrustes vs v5 target |
|---|---:|---:|---:|---:|---:|---:|
| v5 (lookup reference) | 7.29% | 0.7426 | 0.6719 | 0% | 1.0000 | 0.000 |
| v10 (in production) | 22.08% | 0.8769 | 0.7533 | 65.9% | 0.8515 | 0.385 |
| LS logistic on v5 score | 1.39% | 0.7630 | 0.6695 | 0.09% | 0.9410 | 0.3062 |
| anchor logistic (neutral fixed) | 7.77% | 0.7421 | 0.6699 | 0.0% | 0.9952 | 0.4156 |
| envelope-pinned logistic | 7.29% | 0.7426 | 0.6492 | 24.6% | 0.99997 | 0.3921 |
| cubic-logistic in logit space | 7.36% | 0.7410 | 0.6720 | 0.0% | 0.9993 | 0.4236 |
| **affine LS + calibrated clip (v11)** | **5.65%** | **0.7466** | **0.6712** | **0.0%** | **0.9835** | **0.0634** |

Two facts decide the design:

1. Every extra degree of freedom that improves the *marginals* (anchor/cubic/envelope logistic)
   **worsens** the target coordinates: `0.392–0.424`, i.e. not better than v10. The diffusion
   target is sensitive to the exact weight profile, not to the marginal histogram.
2. The affine transfer of the v5 score reproduces the v5 target almost exactly
   (`Procrustes 0.0634`, scale `0.998`) with `0.0%` of edges >10% apart and `98.4%` sign
   agreement, while its marginal statistics stay close (`q50 0.7466`, `mean 0.6712`).

The issue's `enhanced_share 7–10%` band is the one target the affine map does not meet
(`5.65%`). Forcing the neutral crossing onto the 92.7 percentile (anchor logistic) does reach
`7.77%` but raises the Procrustes residual to `0.416`, i.e. worse than v10 and in conflict with
the issue's own "residual significantly below 0.385" requirement. The tire-kick bands were
proxies for target fidelity; the Procrustes criterion is the causal one, so v11 keeps the
affine transfer and records the 5.65% deviation explicitly rather than trading away the target.

## v11 mechanism

```
z     = 2.0 s_abs + 0.5 s_global + 0.2 Σ_k (|c_k|/Σ|c|)(1 − r_k)
m(z)  = clip(a + b z, L, H)             a = −0.2781295757, b = 0.2699538669
                                        L = −4.5139379954, H = 0.5050986914
g_eff = g · clip(‖c‖/‖c_ref‖, 0, 1)     ‖c_ref‖ = ‖c (#572)‖
K     = exp(g_eff · m(z))
```

`a, b` are the least-squares line of `ln K_v5 / g` on `z`; `L, H` are that transfer's extremes.
No lookup table, no motif branch, no double-kernel product, no `+1` head. `g_eff` makes the
kernel continuous at `c = 0` for every path (`K → 1`) while returning exact ones at `‖c‖ = 0` or
`g = 0`; on the frozen calibration `g_eff = g` exactly, so the measured field statistics are the
ones tabulated above.

## Six pre-design questions

1. **Problem**: v10's kernel field is not v5's field, and the resulting coordinate target differs
   (Procrustes 0.385), which is where its `L2|L1` recovery was cancelled by the `L3|L2` loss.
2. **Evidence**: the table above; score-composition correlations; the transfer's span/median/
   crossing; the Procrustes column.
3. **Why v11 acts on it**: it uses the composition that explains the transfer almost perfectly
   and the simplest analytic shape that reproduces the target coordinates.
4. **Difference from v10**: unsigned 0.2 block term, no `m(0)=0`, no `τ`; affine transfer with a
   calibrated envelope; curvature-continuous gain.
5. **Judgement**: kernel and target criteria here; the recall gate belongs to a later run issue.
6. **Knowledge if the next run fails**: field-level fidelity (Procrustes 0.063) is not sufficient
   for the recall gate, so the deficit would be in the training dynamics rather than the target.
