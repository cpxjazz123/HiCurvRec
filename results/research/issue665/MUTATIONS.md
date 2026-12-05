# FFL v2 mutation record

Each entry names the wrong variant and the production assertion that catches it.

| # | Mutation | Caught by |
|---|---|---|
| 1 | Replace the `0.5/0.5` two-scale mixture with `1.0/1.0` | `test_sph_coefficient_mutation_changes_the_known_answer`: known `d=0` value must equal `1+beta`; mutant differs by >1e-6 |
| 2 | Flip the spherical sign to `1 - beta(1-phi)g` | `test_sph_sign_mutation_breaks_the_lower_bound`: production must be `>=1`; mutant has values below 1 |
| 3 | Leave self-loops in the Jaccard neighbour set | `test_jaccard_self_loop_mutation_changes_phi`: production equals the self-loop-cleared phi; mutant differs |
| 4 | Return the motif adjacency plus an identity diagonal at `beta=0` | `test_zero_curvature_self_loop_mutation_is_rejected`: production must equal `A_FFL` exactly; mutant has nonzero diagonal |
| 5 | Hash the undirected graph instead of the forward FFL graph | `test_target_hash_mutation_changes_content_digest`: FFL builder digest must equal `graphffl.build_arrays`; the wrong-hash digest differs |

The tests are in `tests/test_overlapdamp_mutation.py`; all five must pass.
