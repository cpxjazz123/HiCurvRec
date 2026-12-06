# Issue #725 contract — RecipDualGeometryRQ

## Mode

`FROZEN`. New tree copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq`; target/VQ/seed/Stage3
protocol unchanged. Single official run.

## Mechanism

    c_- = -0.1 (hyperbolic),  c_+ = +0.1 (spherical)
    g_i = sigmoid(MLP(quantized_i))
    L_i = g_i * Huber(d_{c_-}^2) + (1-g_i) * Huber(d_{c_+}^2)

Two fixed-curvature squared-geodesic experts share one readout. The gate is
training-only. This tests whether per-item geometry selection preserves the
hyperbolic term that the v2 global scalar lost.

## Acceptance

- `d_c^2` at `c=0` Euclidean; `c=±0.1` finite/symmetric; gate endpoints equal
  the corresponding single-expert loss.
- Head and gate gradients nonzero; 5+ mutations; 4-rank gloo DDP.
- Stage2 1000 epochs, four ranks, seed 42; SID metrics before Stage3.
- Stage3 150 epochs/beam 20; Stage4 PASS; R2 six pieces.
- Stage3 hits >= **2,402** (`baseline_ref=2,372` + 30) or valid negative.
- Report gate distribution, both expert losses, and paired comparisons.
