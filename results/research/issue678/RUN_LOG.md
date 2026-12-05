# Issue #678 run log — SphericalCurvQuantRQ v2 on m3

## C1. Positive combinatorial curvature calibration

- Formula (fixed before Stage2, no test-recall input): mean local clustering
  coefficient of the m3 motif graph, over nodes with motif degree > 1.
- `kappa_pos = 0.4290848290232162`.
- Bounds `c_min = 0.05`, `c_max = 0.5`; `c = clamp(kappa_pos, c_min, c_max) = 0.4290848290232162`.
- `R = 1 / sqrt(c) = 1.5267258740644345`.
- Source: `results/research/issue678/curvature_c.json`, `curvature_c.log`.
- The first c_max=0.05 attempt set c=0.05; that is a bound, not the formula's
  value, and it drove the L1 codebook into collapse.  The relation
  `R=1/sqrt(c)` is 4.472 in that attempt.  The final run uses the formula value
  above and is the only official generation.

## C2. Stage2 — spherical path activation

- Candidate: `stage2_RQ-VAE/TIGER_2018_graphm3_sphericalquant_v2_rq`.
- Run: `stage2_c3e83f8a375144d0ac7c749756ef9cb6` (4 ranks, 1000 epochs, seed 42,
  KMeans `random_state=42`).
- Activation assertion in `train_rqvae.py`: all 3 RQ levels must be
  `SphericalVQLayer`; a c=0 / Euclidean fallback raises at startup.
- `graphcoord_summary.json`:
  - `spherical.layer_count = 3`
  - `spherical.geodesic_assignment_share = 1.0`
  - `z_norm_q50 = 2.3967`, `q90 = 2.4178`, `q99 = 2.4401`, `max = 2.4786`
  - `z_over_R_max = 1.6235`
  - `code_radius_mean = 1.52661`, min/max 1.52661/1.52661
- Codebook occupancy: L1 256, L2 256, L3 253.
- Collision: `0.27706107639588795` (`< 0.40` gate); SID
  `d9a20d79c793182e820225903c4da2f05134b564e440415ffe702a7320e1e8eb`.
- Layer record: `results/stage2_RQ-VAE/TIGER_2018_graphm3_sphericalquant_v2_rq/stage2_metrics/d9a20d79c793182e820225903c4da2f05134b564e440415ffe702a7320e1e8eb.json`.
- `l1_hard_er = 8.132410111946067`; `l1_pos_prefix_hit = 0.031406`;
  `l1_neg_prefix_hit = 0.003862`; L1/L2/L3 entropy 7.9921 / 12.6169 / 12.6175 bits.
- Target: `results/research/issue488/motif_tri_coords.npz`, digest
  `48869ef82849b37341c96fd47986e1d35286300da4e7b37b012cbec5f3c6aae3`,
  coverage 0.7913727071155009.

### Implementation defects found and resolved during Stage2

1. The unregularized spherical codebook collapsed onto a single L1 direction
   (`l1_unique=1`), giving collision 0.98.  The fix adds a mean off-diagonal
   cosine penalty (`0.1 * mean_{i!=j} cos(e_i,e_j)`) to the spherical quantizer
   loss and enables the existing Sinkhorn balancing for every spherical level,
   not only the last.  Both changes are in the candidate's `model/layers.py`;
   the final run above is post-fix.
2. The c=0.05 bound attempt was rejected as a formula bug: with
   `c_max=0.05` the codebook collapsed and the value ignored `kappa_pos`.
   The final calibration uses the formula value and `c_max=0.5`.

## C3. Stage3

- Official generation: `Dec-06-2026_01-21-59` (launched 2026-12-06T01:18:24+11:00).
- 4 ranks, 150 epochs, seed 42, beam 20; `stage3_completed_epochs=150`,
  `stage3_world_size=4`.
- Result: `1,883 / 24,772` hits, `R@10 = 0.0760132408`; `R@5 = 0.0636605845`.
- Trace: `decode_trace.npz`, four shards, and `decode_trace_table.csv` present;
  Stage4 reproduced the archived recall/ranks.
- Comparisons: baseline_ref 2,367 (-484, -1.9538 pp), S(m3) 2,397 (-514,
  -2.0749 pp), #488 2,468 (-585), base_rq 2,093 (-210), R2 163 2,550 (-667),
  R2 123 2,566 (-683).
- Row-level against baseline_ref: 240 gained, 724 lost, net -484; 964/24,772
  rows disagree.

## C4. Stage4 / R2

- Stage4 `audit_20261205T143030Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: `r2:genrec/361/` (52 files; Stage2 source tar, SID, checkpoint, recall,
  decode trace, trace table, binding/manifest).
- Ledger entry key `TIGER_2018_graphm3_sphericalquant_v2_rq/d9a20d79c793`.
- Tests: `57 passed` in `stage2_RQ-VAE/TIGER_2018_graphm3_sphericalquant_v2_rq/tests`.

