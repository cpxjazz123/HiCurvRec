# Issue #1151 contract - v60d external frozen Delta (Stage-2 only, no training)

**INFRA_MODE = FROZEN.** No Stage2/SID/Stage3/Stage4/R2 training; no Stage3
rerank; no tuning.

## Blocking fix

`#1150` passed the offline gate but the trainer built `Delta` from the live
residual `r=z-q1`. If `r -> 0`, `head(r) -> bias` and the auxiliary loss can
collapse without learning curvature. v60d instead uses an **external frozen**
target built once from the frozen Phase-1 encoder:

```text
r^(0)_i = z^(0)_i - q1_i
Delta_i = beta_C * (I - P0_C)[u_C(i) * r^(0)_i]   (float64)
```

- `frozen_delta.npz` stores `delta`, `delta_perm`, `valid`;
- SHA `e5b56f13...`; `delta.requires_grad == False`;
- training loads the same target for every epoch; `head(r_live)` is the only
  input to the auxiliary loss.

## Direction/collapse gates

- `cos(grad_r L_aux, -r) < 0.9` (pure contraction rejected).
- frozen target non-absorbable ratio `>= 0.10`.
- `P0 Delta <= 1e-12` in float64.
- future-run collapse gate: `mean||r_live|| >= 0.7 * mean||r0||`.

## Tests

`pytest` must pass all mechanism tests on a host with the frozen assets; on a
clean checkout host-local tests are skipped via `pytestmark = skipif`.

## Acceptance

- external target SHA/digest recorded; no live target construction in the loop;
- direction and non-absorbable gates PASS;
- tests pass and logs/SHAs match;
- no training.
