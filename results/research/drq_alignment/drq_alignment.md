# DRQ alignment (group 6)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq` @ `5ef715bf2775a6be6b9692e0354ba3d1a7188a52`
- source digest: `9ae7ee740eaffdbfee17ef60b91cb695302aef497ff62ab76615c031dbd33579`
- config sha256: `None`
- reference: arXiv:2606.01844v1
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| stage1_is_a_continuous_vae | 0.000e+00 | 1.0e-06 | True |
| posthoc_residual_kmeans_matches_the_paper | 0.000e+00 | 0.0e+00 | True |
| overlap_rate_and_keff_match_eq1 | 0.000e+00 | 1.0e-08 | True |
| fitted_checkpoint_reproduces_the_sid | 0.000e+00 | 0.0e+00 | True |
| real_continuous_step_then_refit_export | 0.000e+00 | 0.0e+00 | True |
