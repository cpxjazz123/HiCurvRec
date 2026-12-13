# Issue #1148 contract - v60 frozen-L1 residual shape mode (owner-corrected)

**INFRA_MODE = FROZEN.** The issue forbids training: only code, mechanism tests,
and offline pre-training diagnostics are allowed. No Stage2/SID/Stage3/Stage4/
R2 run, no replay, no checkpoint produced.

## Root-cause target

Historical v51b-v58 changed the L1 prefix through a shared readout target. The
archived damage was concentrated in L1 (`fullDelta/L1Delta` mean 0.1514) while
only `L3|L2` improved. v60 freezes L1 and places curvature on the residual
stream only.

## Frozen L1

```text
z0 = E_phi0(x)                 # frozen Phase-1 Stage-2 encoder
q1 = C1[KMeans(z0)]            # frozen Phase-1 L1 assignment
```

`v60_wiring` loads checkpoint `rqvae_best.pth` (SHA `d4b70223...`), sets
`requires_grad_(False)` on the frozen copy and on the trainable model's L1
codebook. The frozen L1 token sequence is checked `array_equal` against the
authoritative SID `221404d6...` (9,922/9,922 L1 ids).

## Residual wiring

```text
z     = trainable_encoder(x)
q1    = frozen_l1(x)
r     = z - q1
q2,q3 = trainable L2/L3(r)
q_res = q2 + q3
x_hat = trainable_decoder(q1 + q_res)
loss  = MSE(x_hat, x) + (quant_loss_L2 + quant_loss_L3)/2
        + graph_coordinate_loss(head, r, Delta_i, valid)
```

`graph_coordinate_loss` reads only `r`; it does not read `q1`. `model/*.py` is
4/4 byte-identical to the frozen baseline.

## Owner-corrected shape target (per item, rank 32)

```text
F_ij      = 4 - d_i - d_j + 3 T_ij
F_orth    = F - E[F | (min d_i,d_j, max d_i,d_j)]
w_ij      = exp(clip(F_orth_ij / mean|F_orth|, -3, 3))   # signed, no |F|
L_C       = D_C - A_C . w_C                              # symmetric, row sums zero
u_C       = eigenvector at the largest non-uniform eigenvalue of L_C
             (sign: max-|u| entry positive, ties lowest index)
spread_C  = std(F_orth on C edges)
beta_C    = spread_C / (1 + spread_C)
Delta_i   = beta_C * (I - P0_C)[u_C(i) * r_i]            # per-item 32-d
P0_C      = 11^T/n_C, applied over the full component by its exact mean
```

`u_C(i) * r_i` keeps within-component item differences; no constant vector is
broadcast. The target is detached from the encoder (moving target), while the
head gradient reaches only `r`.

## Half-split control (implemented, not run)

`shape_mode.half_split_components` assigns whole components to true-Delta or
permuted-Delta by `sha256("issue1148:<lowest item id>") & 1`. A future
authorized run must report `L2|L1`, `L3|L2`, and the permutation p-value within
the same run; no extra run/seed.

## Acceptance (this issue)

1. L1 frozen: token sequence bitwise invariant across a training step; frozen
   encoder/L1 codebook receive no gradient; L1 tokens equal the authoritative
   Phase-1 SID (`l1_mismatches=0`).
2. Residual wiring: L2/L3/encoder receive gradients; L1 codebook gradient is
   `None`; head reads `r` only.
3. Zero flow: constant curvature gives `beta=0`, `Delta=0`; `P0 Delta=0`;
   `L_C 1=0`.
4. Offline gate: `Delta` max >=1e-6, beta-zero <95%, `|rho(w, d_i+d_j)| <=0.3`.
5. `model/*.py` 4/4 unchanged; no training.

Future-run gate (not executed): any L1 displacement -> INVALID; `L2|L1 <=
0.3216` or `full <= 2,136` closes the Stage-2 curvature channel.
