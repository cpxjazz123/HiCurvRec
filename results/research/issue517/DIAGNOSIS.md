# Issue #517 diagnosis — #513 is not a verdict on Gyro-Linear; two audited defects

## Observation

#513 (`graphm3_gyrocurv`, R2 220) reached R@10 `0.091071` (2,256 hits, −212 vs
`graphm3`) with final curvature `[-4.87e-6,-3.13e-6,-1.06e-6,-3.28e-6]` and
`sign_probe` 0/20 on the required finite-target sign recovery.

## Audited defects (this round's premise)

| id | defect | evidence |
|---|---|---|
| H64 | the even radial compression `r/sqrt(1+0.8a(c)r²)` adds a term `−0.4|c|r³μ` to both branches, 2.4× larger than the hyperbolic `+0.167|c|r³μ(1−μ²)` term; it bends `d(c)` into a U shape, destroys finite-curvature sign identifiability, and creates an artificial symmetric well that pulls `α` back to zero | `#513 sign_probe.log` 0/20; trajectory 1.4e-3→3e-6 |
| H65 | `GyroLinear.__init__` used `xavier_normal_` directly instead of `nn.Linear`'s default sequence and the trainer's `xavier_init` skipped it, so the cold-start RNG stream diverges from `graphm3`; `bank.state_dict()` was not persisted in the head checkpoint | code audit of #513 |

## Mechanism repair

- Hyperbolic branch: delete the compression; use the exact all-real identity
  `asinh(sinh(u)μ)/s` with `u=s·r`, split at `u=15` into the log form so
  float32 never overflows and reverse-mode never sees `0·inf`.
- Spherical branch: quartic compression `r_e=r/(1+(sr/β)^4)^{1/4}`, `β=1.35`,
  whose expansion has no `O(c)` term; `s·r_e<1.35` always.
- Small-curvature window: `rμ−(c/6)r³μ(1−μ²)` with the un-compressed `r`.
- Cold path remains bitwise `F.linear`; `d(c)` must be strictly monotone on
  `[-0.45,+0.45]` and the sign probe must be 20/20 with `|c|>0.15`.
- `GyroLinear.reset_parameters` matches `nn.Linear` exactly; the trainer's
  `initialize_tiger_weights` includes `GyroLinear`; the head is xavier-initialized
  explicitly; `bank.state_dict()` is persisted (already present in #513's save).

## Competing explanations

| id | statement | status |
|---|---|---|
| H64 | the U shape is the compression's fault; removing it restores monotonicity and 20/20 sign recovery | UNTESTED |
| H65 | the cold-start RNG divergence (not the geometry) caused part of the −212 gap | UNTESTED |
| H66 | even after both fixes the mechanism still loses to `graphm3` | UNTESTED |

## Six pre-training answers

1. **Problem**: #513's curvature collapsed and its required sign test failed;
   audit says the compression and RNG are at fault.
2. **Evidence**: 0/20 sign probe, 1.4e-3→3e-6 trajectory, and the RNG/init divergence.
3. **Mechanism action**: monotone hyperbolic identity, quartic spherical
   compression with no first-order term, exact RNG alignment.
4. **Substantive difference**: same two-end Gyro-Linear design, but the radial
   map no longer contributes an O(c) contraction in either sign.
5. **Judgment**: 20/20 sign recovery, strict monotonicity, bitwise cold
   equality including initialization, then paired R@10 vs `graphm3`.
6. **Knowledge if it fails**: separates "U-shape artifact" from "Gyro-Linear
   direction is wrong"; a negative result closes the four-generation
   readout-geometry line.
