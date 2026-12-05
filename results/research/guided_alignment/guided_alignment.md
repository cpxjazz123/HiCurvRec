# Guided SID alignment (group 5)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq` @ `b2b2c429854ff05983558906a95575656bc8afe7`
- source digest: `e5e962a0b46466f6b80d565b198b7143951509a5a5d4429b47f8cdf05d468a98`
- config sha256: `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- reference: arXiv:2609.22227v1
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| trie_merge_matches_the_paper_rule | 0.000e+00 | 0.0e+00 | True |
| bucket_map_has_the_fixed_budget_and_full_coverage | 0.000e+00 | 0.0e+00 | True |
| forced_first_code_trains_and_keeps_finer_levels_standard | 0.000e+00 | 0.0e+00 | True |
| bucket_means_initialise_the_guided_level | 0.000e+00 | 0.0e+00 | True |
| export_and_reload_keep_the_guided_first_code | 0.000e+00 | 0.0e+00 | True |
