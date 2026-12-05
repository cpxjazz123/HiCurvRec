# Rotation Trick alignment (issue #655)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq` @ `14f414c64696240ef26e726c7096db6afb844a15`
- source digest: `5f51eb2b28101d2dac7c1c988c0023d3163da63803f3ad5ed2c8d86e51a9182a`
- config sha256: `1a236440215c87051bd920e98bf9828b32e14fec3bbf0919a3f4593e8e35fc19`
- reference: arXiv:2410.06424v2 + cfifty/rotation_trick@99104924
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| normal_branch_matches_author_vjp | 6.258e-07 | 1.0e-06 | True |
| tiny_norm_normal_branch_matches_author_vjp | 5.960e-08 | 1.0e-06 | True |
| exact_antipodal_plane_and_complement | 5.960e-08 | 1.0e-06 | True |
| exact_antipodal_small_norm_uses_true_unit_axis | 5.960e-08 | 1.0e-06 | True |
| hard_forward_is_the_nearest_code | 0.000e+00 | 1.0e-06 | True |
| real_model_forward_backward_is_stable_and_hard | 0.000e+00 | 0.0e+00 | True |
