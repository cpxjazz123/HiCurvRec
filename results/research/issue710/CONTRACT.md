# Issue #710 contract — SignedGeodesicRecipRQ

## Mode

`FROZEN`. New tree copied file-by-file from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq`; target and VQ are unchanged.
Only `train_rqvae.py`, the new geodesic module/tests and the DDP smoke differ.

## Mechanism

    c = 0.5 * tanh(theta_c), theta_c init 0
    z_c = exp_c(head(quantized)), x_c = exp_c(target)
    d_c = geodesic distance on the constant-curvature manifold
    loss = Huber(d_c; delta=GRAPH_HUBER_DELTA)

`c>0` spherical, `c<0` hyperbolic, `c=0` Euclidean. The `c=0` branch reproduces
the frozen component Huber bit for bit and carries a first-order straight-through
derivative in `c` so the curvature can leave zero. No graph curvature is used.

## Acceptance

- C1 provenance: baseline Git SHA and per-file SHA-256.
- C2 c=0 loss bitwise baseline; theta gradient nonzero.
- C3 exp/log inverse; sphere/hyperbolic/euclidean continuity; distance symmetry,
  nonnegativity, triangle inequality; antipodal/large clamp finite.
- C4 c can move both directions; 5 mutation checks.
- C5 real 4-rank DDP smoke.
- C6 Stage2 1000 epochs, four ranks, seed 42; SID metrics before Stage3.
- C7 Stage3 150 epochs/beam 20; Stage4 PASS; R2 six pieces.
- C8 report vs 2,132 / 2,162, base_rq, R2 163/123, first-loss and `er`.
