# Issue #345 — mutation record

| id | mutation | catching assertion |
|---|---|---|
| M1 | the head's input switched to the pre-quantisation latent | `tests/test_rolehead.py::test_l1l2_only_input` (`pre != prefix_quantized`) + `test_rolehead_mutation.py::test_pre_quant_input_mutant_is_caught` |
| M2 | the L3 codes allowed into the input | `test_l1l2_only_input` (perturbing the L3 codebook changes nothing) |
| M3 | the class-wise pos_weight dropped | `test_rolehead_mutation.py::test_pos_weight_mutant_is_caught` |
| M4 | the auxiliary gradient cap removed | `test_rolehead_mutation.py::test_cap_mutant_is_caught` |
| M5 | the stratified thresholds ignored (counts > 0) | `test_rolehead_mutation.py::test_l3_inclusion_mutant_is_caught` (the label mean ~0.5 vs >0.9) |
| M6 | the structural degree guard removed | `test_rolehead_mutation.py::test_degree_guard_mutant_is_caught` |
