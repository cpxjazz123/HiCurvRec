# Issue #715 diagnosis — why #710 did not test curvature

## Observation (phenomenon, not root cause)

`#710` official Stage2 `stage2_46454e760b994e9895366ad28236ea7d`:

- `c` starts at 0 and ends at `0.0002631575`;
- `c_grad` is `2.678e-3` at epoch 501, then exactly `0.0` for epochs
  502–1000;
- positive branch 1,499 calls, negative 0, zero 1,501;
- Stage3 2,105 hits, 57 below `S(recip)=2,162`.

The mechanism therefore was Euclidean for essentially the whole run; the
Stage3 number cannot answer whether signed curvature helps recip.

## Competing explanations

- **H1 (mathematical):** the exact geodesic distance has no first derivative in
  `c` at `c=0`; an initialisation at exactly 0 leaves no gradient.
- **H2 (implementation):** after `c` left 0, the loss detached `c`
  (`geodesic_distance`/`_huber_value` used `float(c.detach())`), so the
  curvature was a constant and could never move again. This predicts zero
  `c_grad` even away from `c=0`.
- **H0 (null):** recip is Euclidean and curvature is genuinely useless.

## Evidence

| evidence | H1 | H2 | H0 |
|---|---|---|---|
| `training_metrics.jsonl` epoch 501 `c=1.75e-4`, `c_grad=2.68e-3` | supports | supports the first step | neutral |
| epoch 502–1000 `c=2.63e-4`, `c_grad=0.0` while `graph_weight` grows to 0.02 | cannot explain by itself | **supports** | compatible but not tested |
| `model/geodesic.py::_huber_value` calls `geodesic_distance`, which reads `float(c.detach())` | — | **direct code evidence** | — |
| negative branch never called (`negative_calls=0`) | expected from `c_init=0` | expected | not a test |

The first step at epoch 501 is exactly the straight-through finite-difference
term in the `c=0` branch. From the next batch onward `c != 0`, the code took the
detached path, so the reported `c_grad=0` is an implementation defect, not a
property of the manifold. H1 is real for the *initial anchor* but is not a
sufficient explanation of the sustained zero. H0 is **UNTESTED**: the run never
called the negative branch and never exercised a learnable `c`.

## Fix under test

1. `c = c_max * tanh(theta)`, `c_max=0.5`, `theta0 = atanh(-0.1/0.5)`, so the
   official run starts on the hyperbolic branch.
2. Replace the Huber on `d_c` with a Huber on `s = d_c^2` and keep the full
   autograd path through `c` (no `detach`). `∂s/∂c` at `c=0` is nonzero by
   construction (the linear term of `d_c^2`), so the mechanism is identifiable.
3. Keep an explicit `c=0` control branch that returns the frozen recip
   `graph_coordinate_loss` bit for bit. It is not used by the official run.
4. Record `c`, mean `|∂L/∂θ_c|`, and positive/negative/zero branch calls every
   epoch; fail closed if an active epoch keeps a zero curvature gradient.

## Six pre-training questions

1. **What problem is solved?** #710's curvature never left zero, so its Stage3
   result does not test signed curvature.
2. **What evidence identifies this cause?** The per-epoch metrics show a single
   nonzero `c_grad` at epoch 501 and exactly zero thereafter; the source reads
   `float(c.detach())` inside the c-dependent distance.
3. **Why does the new mechanism act on it?** Nonzero `c_init=-0.1` starts on the
   hyperbolic branch; `s=d_c^2` is differentiable in `c` everywhere used, with a
   nonzero linear term at 0; `theta_c` is in the optimizer and its gradient is
   all-reduced across ranks.
4. **What is materially different from #710?** A different parameterisation
   (nonzero `theta`), a different loss (`Huber(d_c^2)` instead of `Huber(d_c)`),
   and a differentiable distance implementation that does not detach `c`.
5. **How is success measured?** Primary: `c_grad` nonzero on every active epoch,
   negative branch called, and `c` moving; scientific: Stage3 hits >= 2,162.
6. **If it still fails, what is learned?** If `c` is learnable and the negative
   branch is active but hits < 2,162, that is the first valid negative result for
   signed reciprocal curvature; if `c_grad` is again zero, the implementation is
   defective and must be fixed before any scientific verdict.
