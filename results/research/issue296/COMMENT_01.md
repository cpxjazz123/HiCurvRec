## #296 — acceptance frozen; INFRA_MODE=FROZEN; three Stage2 runs (candidate + two controls)

Acceptance O1–O4 in `results/research/issue296/RUN_LOG.md`; body sha `e25fa7512f6b9207…`.

The mechanism: after the native init (Xavier + KMeans), the L1 codebook moves toward each bucket's
percentile-weighted latent centroid by the pre-registered rho = 0.25; buckets with fewer than 3
supported items keep the native vectors; executed once under `torch.no_grad`; only L1 is touched.
Signals: curvature (the #291 conditional percentiles), co-occurrence (the same-cell percentile of the
pair multiplicity), within-cell shuffled curvature (seed 42). Pre-training checks: the off switch
reproduces the native init bitwise; the movement changes only L1 (tests 2/2 PASS).
