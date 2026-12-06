# Issue #715 contract — SignedGeodesicRecipRQ v2

## Mode

`FROZEN`. The candidate is copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (not from #710's closed
tree). Only `train_rqvae.py`, `model/geodesic.py`, the dedicated tests and the
DDP smoke differ. The frozen baseline tree is not modified.

## Root cause addressed

#710 took the derivative of an exact geodesic distance with `c` detached after
`c` left zero, so `c_grad` was nonzero for one batch and zero for the remaining
499 active epochs. The measurement therefore never tested signed curvature.

## Mechanism

    c = c_max * tanh(theta),  c_max = 0.5
    theta_0 = atanh(c_init / c_max),  c_init = -0.1
    z_c = exp_c(head(quantized)), x_c = exp_c(target)
    s_c = d_c(z_c, x_c)^2
    loss = Huber(s_c; delta=GRAPH_HUBER_DELTA)
         = mean( 0.5*s_c^2           if s_c <= delta
                 delta*(s_c-0.5*delta) otherwise )

`c>0` is spherical, `c<0` hyperbolic (`R=1/sqrt(-c)`), and `c=0` is a
**control branch** that returns the frozen recip `graph_coordinate_loss` on
`d` bit for bit. The official run uses `c=-0.1`, i.e. the hyperbolic branch.
`theta_c` is an optimizer parameter; its gradient is all-reduced like the
readout head.

The squared distance is evaluated with `c` as a tensor (no `detach`), so
`∂s_c/∂c` is nonzero. At exactly `c=0` the distance value is the Euclidean
squared norm, with the linear-in-c coefficient attached as a straight-through
term, so the `c=0` distance derivative is nonzero as required by the tests.

No graph curvature enters `c`; no behavior positive/negative pairing is used.

## Acceptance

- C1 provenance: source Git SHA and per-file SHA-256.
- C2 `c=0` control loss bitwise equals frozen recip loss; `d_c^2(0)` bitwise
  Euclidean squared; `∂d_c^2/∂c != 0` at `c=0`.
- C3 exp/log inverse; sphere/hyperbolic/Euclidean continuity; symmetry,
  nonnegativity, triangle inequality, antipodal/large clamp finite, no NaN.
- C4 `c_grad != 0` at `c_init=-0.1`; synthetic data moves `c` in both
  directions; >=5 mutations detected.
- C5 real 4-rank DDP smoke (`world_size=4`).
- C6 Stage2 1000 epochs, four ranks, seed 42, KMeans `random_state=42`; SID
  metrics (`l1_hard_er`, entropy, collision, occupancy) recorded before Stage3.
- C7 Stage3 150 epochs, seed 42, beam 20; Stage4 PASS / archive_ready /
  issues=[]; R2 six-piece archive.
- C8 report against `baseline_ref(recip)=2132`, `S(recip)=2162`,
  `base_rq=2093`, R2 163=2550, R2 123=2566, with paired differences and
  row-level swaps; separate c trajectory, every-epoch c_grad, branch shares.

## Falsifiable predictions

- P1: active epochs have `c_grad != 0`; a sustained zero is an implementation
  failure, not a scientific result.
- P2: `c` remains negative or at least stays away from the numerical-zero
  plateau; negative-branch calls > 0.
- P3: if the mechanism is scientifically useful, Stage3 hits >= 2162; if it is
  not, hits < 2162 with a demonstrably learnable `c` is a valid negative result.
