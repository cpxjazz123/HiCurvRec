# Issue #667 L3 commitment alignment

- candidate tree: `stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq`
- before tree commit (#666): `f795cdcb90955b971c67756de27286edb98a89c1`
- after commit: `83088739d8725900484c2bccd146f2dc044ad711`
- source digest: `29e6673af4a1b39514d91fa4d4977e80a0f669bdcc9df8da1223e99dec1b177d`
- config sha256: `1a236440215c87051bd920e98bf9828b32e14fec3bbf0919a3f4593e8e35fc19`
- reference: `arXiv:2410.06424v2 + cfifty/rotation_trick@99104924`
- verdict: **ALIGNED**

Command: `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue667/l3_commitment_alignment.py`

| behavior | max abs error | threshold | result |
|---|---:|---:|---|
| l3_commitment_vjp_matches_the_true_recursion | 0.000e+00 | 1e-06 | PASS |
| old_l3_special_case_deviated_from_the_true_recursion | 1.071e-01 | 1e-06 | PASS |
| l1_commitment_vjp_matches_the_true_recursion | 0.000e+00 | 1e-06 | PASS |
| l2_commitment_vjp_matches_the_true_recursion | 0.000e+00 | 1e-06 | PASS |
| hard_codes_and_sid_are_unchanged | 0.000e+00 | 0e+00 | PASS |
| commitment_sends_no_gradient_to_the_codebooks | 0.000e+00 | 0e+00 | PASS |
| codebook_gradients_match_the_standalone_recursion | 0.000e+00 | 1e-06 | PASS |
| single_reconstruction_rotation_still_matches_the_author | 4.768e-06 | 4e-05 | PASS |
| regression_normal_branch_matches_the_author | 0.000e+00 | 1e-06 | PASS |
| regression_tiny_norm_branch_matches_the_author | 0.000e+00 | 1e-06 | PASS |
| regression_exact_antipodal_plane_rotation | 5.960e-08 | 1e-06 | PASS |
| regression_stop_gradient_at_the_code | 0.000e+00 | 0e+00 | PASS |

The removed #652 branch used `MSE(e - sg(q0) - sg(q1), sg(q2))`; the
fixed L3 term is `MSE(r3, sg(q3))` with `r3` taken from the true
rotation-based residual recursion.
