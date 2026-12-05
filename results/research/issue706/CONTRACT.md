# Issue #706 contract — MagneticCurvRQ

## Mode

`FROZEN`. New tree copied file-by-file from the frozen
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`; only `ARM_NAME` changed plus
the new mechanism module, its tests, the DDP smoke and the trainer wiring.

## Mechanism

For the frozen directed forward graph `W` (zero diagonal):

    A_s = W + W^T
    S = sign(W - W^T)
    L_q = diag(A_s 1) - A_s * exp(i*2*pi*q*S), q = 0.25
    R = real/imag of the 16 largest-eigenvalue eigenvectors, phase-fixed
    c = 0.5*tanh(theta_c), theta_c init 0
    alpha = clamp(theta_alpha, 0, 1), theta_alpha init 0
    T = (1-alpha)*T0 + alpha*exp_c(R)

`T0` is the frozen FFL target, bitwise unchanged when `alpha=0`. No graph
curvature enters `c`; `c` is learned only through `theta_c`.

## Falsifiable prediction

If the complex phase plus learned curvature adds the missing ffl signal, the
official Stage3 hits exceed `S(ffl)=2,354`. If `alpha` stays 0, the mechanism is
inactive and the run is invalid; if active but below 2,354, it is a negative
result.

## Acceptance

- C1 provenance: baseline Git SHA and per-file SHA-256 recorded.
- C2 alpha=0 bitwise T0; q=0 symmetric real-block; Hermitian spectrum.
- C3 direction-sensitive same-degree pair differs.
- C4 exp_c identity/continuity; alpha/c gradients; alpha/c leave zero.
- C5 five mutation checks detected.
- C6 real 4-rank DDP smoke.
- C7 Stage2 1000 epochs, four ranks, seed 42; SID metrics before Stage3.
- C8 Stage3 150 epochs/beam 20; Stage4 PASS; R2 six-piece archive.
- C9 report deltas vs 2,324 / 2,354 / #683 and activation values.
