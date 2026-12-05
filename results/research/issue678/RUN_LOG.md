# Issue #678 run log — learnable manifold curvature (round 2)

## Owner correction (2026-12-05T14:34Z)

The positive-closure calibration is **void**.  Graph curvature signals
(Ollivier-Ricci, Forman, angle defect, local clustering/closure) must not enter
the manifold curvature `c`.  Round 2 uses a Stage2-optimized scalar curvature.

## C1. Learnable curvature definition

- `c = c_max * sigmoid(theta)`.
- `c_max = 0.5`, `c_init = 0.25`, `theta_0 = logit(0.25/0.5) = 0`.
- `R = 1/sqrt(c)` recomputed every forward; `theta` is in the Stage2 optimizer.
- No graph curvature in the `c` computation.  `kappa_pos=0.4290848290` is kept
  only as a report-level diagnostic from the old calibration file.
- `c=0` remains the bitwise Euclidean control branch.

## C2. Activation evidence

- Stage2 run `stage2_4a927e198af44f859fa7ab1cdcca9efb`, 4 ranks, 1000 epochs,
  seed 42, KMeans `random_state=42`.
- `c_init = 0.25`; `c_final = 0.3756237030`; `R_final = 1.6316368498`;
  `theta_final = 1.1052761078`; `c_grad_last = 0.0172168873` (nonzero at the
  final epoch; trajectory recorded in `training_metrics.jsonl`).
- All 3 RQ levels `SphericalVQLayer`; `geodesic_assignment_share = 1.0`;
  `z_over_R_max = 1.6590`; code radius mean/min/max `1.631637`.
- SID: collision `0.2556944164` (< 0.40), occupancy `256/255/250`,
  quant error `0.643` (warning only), effective rank `2.335`.
- Layer record: `results/stage2_RQ-VAE/TIGER_2018_graphm3_sphericallearn_rq/stage2_metrics/9cff5a4557a57c7ccbc871d7267325465afb9e92e1140f95910def35c8454198.json`.
- `l1_hard_er = 8.2757222201`; entropy `7.9922/12.6627/12.6663` bits.

## C3. Stage3

- Official generation: `Dec-06-2026_01-55-34` (4 ranks, 150 epochs, seed 42,
  beam 20; `stage3_completed_epochs=150`).
- Result: **1,887 / 24,772**, `R@10 = 0.0761747134`, `R@5 = 0.0637...`.
- Deltas: baseline_ref 2,367 (-480, -1.9377 pp); S(m3) 2,397 (-510,
  -2.0588 pp); #488 2,468 (-581); base_rq 2,093 (-206); R2 163 2,550 (-663);
  R2 123 2,566 (-679).
- Row swaps vs baseline_ref: 275 gained, 755 lost, net -480; 1,030/24,772
  rows disagree.
- Decode trace: `decode_trace.npz`, four shards, and `decode_trace_table.csv`
  present; Stage4 reproduced the archived recall/ranks.

## C4. Stage4 / R2

- Stage4 `audit_20261205T150432Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/363/`** (51 files; source tar, SID, checkpoint, recall,
  trace, trace table, binding).
- Ledger key `TIGER_2018_graphm3_sphericallearn_rq/9cff5a4557a5`.

## Tests

- 58 passed in
  `stage2_RQ-VAE/TIGER_2018_graphm3_sphericallearn_rq/tests`.
- New learnable-c tests: positive initialization, nonzero theta gradient,
  c movement after an optimizer step, c=0 Euclidean fallback.
