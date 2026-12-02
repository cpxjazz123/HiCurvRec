# Issue #517 contract — corrected monotone Gyro-Linear (`graphm3_gyrocurv2`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_gyrocurv2_rq` copies
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. The Euclidean VQ/KMeans and
the frozen #488 triangle target are unchanged. Four signed curvatures
`c_m=0.5·tanh(α_m)` are shared by the readout head and the decoder's first
layer; only the distance changes from #513:

- **Hyperbolic** `c<−ε0`, `u=s·r`, `s=√|c|`: no compression;
  `d=(1/s)·asinh(sinh(u)μ)`, evaluated as `asinh(sinh(u_small)μ)/s` for
  `u≤15` and, for `u>15`, as
  `sign(μ)[u+ln((|μ|(1−t)+√(μ²(1−t)²+4t))/2)]/s` with `t=e^{−2u}` — the same
  function, finite for every `u` and safe in reverse mode.
- **Spherical** `c>ε0`: `r_e=r/(1+(sr/β)^4)^{1/4}`, `β=1.35`;
  `d=(1/s)·asin(sin(s·r_e)μ)`; the expansion has no `O(c)` term and
  `s·r_e<1.35`.
- **Window** `|c|≤ε0`: `d=rμ−(c/6)r³μ(1−μ²)` with the un-compressed `r`.
- `c=0` and `cold_curvature=True` are bitwise `F.linear`.

RNG: `GyroLinear.reset_parameters` reproduces `nn.Linear`'s default sequence;
`train_rqvae.initialize_tiger_weights` covers `(nn.Linear, GyroLinear)`; the
head is xavier-initialized explicitly; `bank.state_dict()` is persisted in
`graphcoord_head.pth`. `CurvBank` keeps `weight_decay=0`, `lr=5·LR`, `cmax=0.5`;
curvatures are rebuilt per mini-batch; `sample_geometry` keeps
`_skip_ddp_reduce`.

## Targeted root causes

H64: the even compression made `d(c)` U-shaped and killed sign
identifiability. H65: the cold-start RNG stream diverged from `graphm3`. H66:
does the corrected mechanism beat `graphm3`?

## Falsifiable predictions

- `sign_probe`: 20/20 seeds recover `c<−0.15` for `c*=−0.3` and `c>+0.15` for
  `c*=+0.3`; `d(c)` strictly decreasing on `[−0.45,+0.45]`;
- hyperbolic large-`u` branch equals the small-`u` formula at `u=15`;
- `c=0`/cold stack equals `graphm3` bitwise (values, gradients and same-seed
  initialized weights);
- `‖z‖=100`, zero and collinear vectors at `c=±0.49` stay finite;
- both losses drive α; cold does not; two warm batches work; rank-0 diagnostics
  do not deadlock;
- paired R@10 versus `graphm3` decides H66 and the stage-two decision.

## Boundaries

`FROZEN`; single formal run, seed 42, four cards, 1000 Stage2 epochs, 150
Stage3 epochs, no ablation, no multi-seed, no baseline retraining.
