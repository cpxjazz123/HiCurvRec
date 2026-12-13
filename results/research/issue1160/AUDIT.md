# Issue #1160 audit - v61 diffusion revision

## Verdict

The revised `V61_HYPOTHESIS.md`/`.json` removes the L3 selection-distance
mechanism and replaces it with a pure Stage-2 L3 target diffusion operator.
The native Sinkhorn assignment and cost matrix are unchanged.

## Acceptance map

| requirement | evidence |
|---|---|
| no additive selection-distance term | §7 forbids it; no distance-plus-curvature formula exists in the hypothesis |
| curvature enters graph weights/Laplacian | `w_e=exp(-eta*|kappa_e|)`, `L(kappa)=I-D^-1/2 W D^-1/2` |
| diffusion target, not assignment cost | `H_t(kappa)=exp(-t L(kappa))`, `T_kappa=T0+(H_t(kappa)-H_t(0))T0` |
| fixed coupling normalization | `eta=0` if `ptp(kappa)<=1e-15` or mean is zero; otherwise `eta=1/mean(abs(kappa))` |
| fixed diffusion time | `t=1/lambda_max(L(0))`, with `t=0` for empty graph |
| fixed iteration/tolerance | Chebyshev `K=64`, tolerance `1e-10` |
| zero flow, array-equal | `eta=0`, all `kappa=0`, or all `kappa=constant` -> `T_kappa=T0`; synthetic operator proof passes |
| G1-G4 retained | G1 double-prefix, G2 Jaccard, G3 pre-authorized dump, G4 falsifier |
| no model/framework change | `model/*.py` unchanged; no Stage3/Stage4/R2 |

## Zero-flow proof

`zero_flow_check.py` builds a synthetic 6-node cycle, a fixed target `T0`, and
the three zero-flow curvature cases. All three return `array_equal=true` and
`max_abs_diff=0.0` (`ZERO_FLOW_CHECK.json`). This is an operator-level proof,
not a Phase-1 data run; the implementation segment must rerun the assertion on
the frozen target.

## Boundaries

No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, tuning, or
`model/*.py` change was performed.
