# Issue #505 run log

## Mode

`FROZEN`: the issue authorizes a candidate mechanism and its dedicated tests.
The candidate is a file-for-file copy of the Euclidean
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`, placed at the required
top-level path `stage2_RQ-VAE/TIGER_2018_graphm3_curv_rq`.

## Mechanism files

- `curvature.py`: kappa-Stereographic exp/log/Moebius/distance, Taylor branches,
  safe projections, differentiable batch scale ratio.
- `curvq.py`: `CurvVQLayer` (geodesic code selection, scale-corrected VQ loss)
  and `CurvRQLayer` (manifold residual recursion, tangent STE accumulation).
- `graphm3_curv.py`: frozen #488 triangle target plus the scale-corrected
  geodesic readout Huber loss.
- `model/model.py`: uses `CurvRQLayer`; `train_rqvae.py`: curvature loss, per-
  epoch curvature/rho logging, final curvature metadata.

## Frozen inputs

`motif_tri_coords.npz` sha256
`25cc820cd78e42cf8bedb408d5f6ffae6a440909a0653927a18f1c93e19c5ca1`
(issue #488), coverage 7,852 / 9,922 = 79.14%.

## Tests and smoke

- Full suite `53 passed` (`tests.txt`): zero-curvature componentwise equivalence
  (single level, residual stack, readout loss), manifold identities on
  `c in {-0.2,-1e-7,0,1e-7,0.2}`, Möbius isometry, safe projections, Taylor
  smoothness, scale-ratio = 1 at c = 0, geodesic selection consistency,
  tree/sphere curvature direction, curvature gradients, inherited graphm3
  tests.
- Mutations: `rho=1` and Euclidean distance replacement each fail
  (`MUTATIONS.md`).
- Four-rank gloo smoke `DDP_OK world=4 loss=1.63077188 coord=0.00829349
  c=[0.00025,-0.00025,-0.00025] cg=0.000000` (`ddp_smoke.txt`).

## Stage2 formal run

- run `stage2_9393759b3ab94f109c3048bbdd0296e2`, four ranks, 1024/rank, global
  4096, 1000 epochs, seed 42; occupancy `222/256/256`.
- SID sha256 `901bd5b9df23172525d24920b1c672176b82384d0c92dde159b1db1de9f9e043`;
  exported collision `0.086676`.
- Curvature converged: c_levels `[0.2343, 0.2104, 0.1713]` (sectional
  `[0.9372, 0.8418, 0.6851]`), c_graph `-1.29e-05` (sectional `-5.2e-05`);
  rho_levels `[0.9911, 0.9993, 0.9997]`, rho_graph `1.0001`.
- Audit: `audit_loss=0.045532`, `audit_swap_delta=6.41e-05`, target coverage
  `0.791373`.
- SID gate `allow=true` (collision `0.0867`, quant `0.0616`, rank `4.09`, no
  warnings).

## Reference-trace restoration

The earlier R2-copy cleanup removed the local decode traces of the archived
reference arms. `restore_traces.py` copies the ten needed `decode_trace.npz`
objects back from R2 (numbers 119/123/163/197/201/203/205/206/208/210) and
verifies each sha256 against `r2_ledger.json` before analysis.

## Stage3 and closure

- generation `Dec-03-2026_00-23-36`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.0731874697238818`, `R@10=0.0903035685451316` (2,237 hits).
- paired: vs `base_rq` **+144 (+0.581 pp)**, vs `graphm3` **−231 (−0.933 pp)**,
  vs `graphwedge` −214, vs `graphm3w` −190, vs `graphm4` −69, vs `graphm34`
  −89, vs `graphffl` −67, vs `graphrecip` +105, vs R2 163 −313, vs R2 123 −329;
  first failures `12036/8286/1342/871`; `l1_hard_er=12.101`.
- Curvature: c_levels `[0.2343,0.2104,0.1713]`, c_graph `-1.29e-05`,
  rho_levels `[0.9911,0.9993,0.9997]`, rho_graph `1.00013`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/212/` (52 files).
- Outcome: H42/H43 REFUTED, H44 SUPPORTED; see `VERDICT.md`.
