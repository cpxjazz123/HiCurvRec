# Issue #681 contract — GeodesicLossCurvRQ (m3)

## Mechanism

- The Stage2 VQ codebook, target and allocator are the frozen m3 baseline
  (`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`); `model/layers.py` is
  byte-identical to that tree.
- A scalar signed manifold curvature is learned in Stage2:
  `c = c_max * tanh(theta)`, `c_max=0.5`, `theta=0 => c=0`.
- The readout prediction `z_hat` and target `x` are compared by the geodesic
  distance of the constant-curvature manifold at curvature `c`:
  - `c>0`: sphere, `d = R*acos(cos(q||z||)cos(q||x||) +
    <z,x>/(||z||||x||) sin(q||z||)sin(q||x||))`, `q=sqrt(c)`;
  - `c<0`: hyperboloid-equivalent formula with `cosh/sinh` and `acosh`;
  - `c=0`: `d = ||z-x||`.
  Huber uses the frozen `GRAPH_HUBER_DELTA`.
- At `c=0` the forward loss is the frozen componentwise Huber bitwise; a
  first-order `c` term keeps `theta` gradient nonzero.

## Activation

- `c` and `theta` are logged every epoch; `c_grad` is the optimizer gradient.
- Stage2 summary records `c`, `R`, branch counts, `c_grad_last` and the head
  metadata.  `c` must be nonzero and the sphere/hyperbolic branch must actually
  be called.
- If `c` remains exactly 0 or is tiny while the gradient is nonzero, the round
  is a Euclidean-negative, not a pass.

## Data / protocol

- Inputs: frozen 2018 m3 target `results/research/issue488/motif_tri_coords.npz`
  and frozen Stage2 data; no graph curvature enters `c`.
- Stage2: four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans
  `random_state=42`.
- Stage3: frozen T5, four ranks, 150 epochs, seed 42, beam 20; same-run trace.
- Stage4 PASS/archive_ready and R2 are mandatory.

## Decision

`c` nonzero and branch called and `S(m3) >= 2,397` -> pass; otherwise record
the negative (including a learned `c≈0`) and continue m3 iteration.
