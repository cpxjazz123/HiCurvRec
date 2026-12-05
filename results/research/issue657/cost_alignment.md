# CoST alignment (group 2)

- candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_cost3_rq` @ `8f668e64990d86a42dec09f2cd62ee5f60214853`
- source digest: `776ddf6d4a6027dc273395ba2090e33041ff71e73c0def1e69cda4636ef9e55a`
- config sha256: `df0b40f487b8f17813729f52429fe86f20f1846e81eee0e860f00d2539929295`
- reference: arXiv:2404.14774v2
- verdict: **ALIGNED**

| behaviour | max abs error | threshold | passed |
|---|---|---|---|
| contrastive_loss_matches_paper_eq4 | 0.000e+00 | 1.0e-06 | True |
| quantization_loss_matches_paper_eq3 | 0.000e+00 | 1.0e-06 | True |
| composite_objective_is_the_paper_variant | 0.000e+00 | 1.0e-05 | True |
| shared_codebook_and_unique_triples | 0.000e+00 | 0.0e+00 | True |
| real_path_forward_backward_finite | 0.000e+00 | 0.0e+00 | True |
