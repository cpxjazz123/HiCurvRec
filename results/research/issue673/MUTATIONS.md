# Issue #673 mutation record

| # | Mutation | Caught by |
|---|---|---|
| 1 | Flip the face curvature to `1 + 3/6` | `test_kappa_sign_mutation_changes_face_weight`: production κ must be 0.5 and finite |
| 2 | Drop one incidence entry from a face column | `test_incidence_column_count_mutation_is_detected`: every face column must have 3 nonzeros |
| 3 | Skip the λ clamp and allow >1 | `test_lambda_clamp_mutation_breaks_the_unit_interval`: production λ must lie in [0,1] |
| 4 | Do not symmetrize the face walk | `test_symmetry_mutation_is_detected`: production `P_T` must equal its transpose |
| 5 | Add an identity to an empty face channel | `test_empty_face_channel_mutation_is_detected`: empty face channel must have zero nnz |

Tests: `tests/test_simplicial_mutation.py`; all five pass.
