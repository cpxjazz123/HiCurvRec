# Issue #666 Rotation Trick reconstruction path

- candidate tree: `stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq`
- before commit: `14f414c64696240ef26e726c7096db6afb844a15`
- after commit: `f795cdcb90955b971c67756de27286edb98a89c1`
- source digest: `23c05be3bcabd3d34ee4a687cf07d2ca092c84faaebb6fd18d62ae9004686e8e`
- config sha256: `1a236440215c87051bd920e98bf9828b32e14fec3bbf0919a3f4593e8e35fc19`
- reference: `arXiv:2410.06424v2 + cfifty/rotation_trick@99104924`
- verdict: **ALIGNED**

Command: `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue666/rotation_reconstruction_alignment.py`

| behavior | max abs error | threshold | result |
|---|---:|---:|---|
| real_reconstruction_vjp_matches_author_single_rotation | 5.722e-06 | 6e-05 | PASS |
| float64_reconstruction_vjp_matches_the_author | 1.066e-14 | 1e-12 | PASS |
| old_parallel_chain_term_was_nonzero | 1.389e+01 | 0e+00 | PASS |
| old_full_path_deviated_from_the_author | 1.389e+01 | 1e-05 | PASS |
| decoder_forward_is_the_hard_cumulative_q | 0.000e+00 | 1e-06 | PASS |
| hard_tokens_and_sid_are_unchanged | 0.000e+00 | 0e+00 | PASS |
| reconstruction_sends_no_gradient_to_the_codebooks | 0.000e+00 | 0e+00 | PASS |
| commitment_and_codebook_parts_match_the_standalone_rq | 0.000e+00 | 1e-06 | PASS |
| regression_normal_branch_matches_the_author | 0.000e+00 | 1e-06 | PASS |
| regression_tiny_norm_branch_matches_the_author | 0.000e+00 | 1e-06 | PASS |
| regression_exact_antipodal_plane_rotation | 5.960e-08 | 1e-06 | PASS |
| regression_stop_gradient_at_the_code | 0.000e+00 | 0e+00 | PASS |

The old decoder entry `single + (quantized - quantized.detach())`
kept the author rotation and added the per-level residual-chain VJP;
the fixed entry is `RotationSTE.apply(encoded, quantized.detach())`.
