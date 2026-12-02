# Issue #524 contract — energy-preserving involutive constant-curvature chart

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curvchart_rq`, a file-for-file copy
of `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. Framework paths, launcher, SID
export, logging and frozen hyperparameters are owned by the framework.

## Mechanism (fixed by the issue)
- `CurvChart` is an `RQVAE` submodule (`self.chart`), alpha(4) inside `DDP(model)`.
- `c_k = 0.5*tanh(alpha_k)`; `psi_c` with Taylor/sinh/arsinh branches, `RHO_CAP=3.0`,
  C^1 tangent extension, `psi_{-c}=psi_c^{-1}` (scalar reference in
  `curvchart_reference.py`).
- End-of-epoch-500 calibration: encoder reference radii, 64-point grids, base energies
  on rank 0, broadcast to four ranks for both the latent (h) and motif target (Y).
- Energy ratio `gamma(c)` on the frozen grids; forward `u=f_c(h)/gamma`,
  inverse `h=f_{-c}(gamma*u)`; target `Y_curv=f_c(Y)/gamma_Y`.
- Native Euclidean RQ and native MLP decoder unchanged; readout is the linear head on
  `u_hat`, loss `weight * F.huber_loss(head(u_hat)[valid], Y_curv[valid], delta=1.0)`
  with the linear ramp 0 -> 0.02 over epochs 501-1000.
- `get_indices` applies the chart when enabled; cold epochs 1-500 are bitwise Euclidean.
- alpha optimizer group `lr=5*LR`, `weight_decay=0`; `find_unused_parameters=True`.

## Frozen inputs
`stage0_build_parquet_2018/train.parquet` (`813b24be...b978790`), `undirected.npz`
(`21307d05...5d6b3b`), `item_ids.npy` (`d425d664...15712d`), `metadata.json`
(`7b6ccc7f...c08fa2`), `motif_tri_coords.npz` (`25cc820c...19c5ca1`, digest
`48869ef8...5f3c6aae3`).

## Protocol
Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans random_state=42, no
early stop; collision gate < 0.40; Stage3 150 epochs / seed 42 / beam 20 with same-run
trace; Stage4 `PASS`, `archive_ready=true`, `issues=[]`; R2 archive. No repeat runs.
