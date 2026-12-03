# Issue #536 mutations

| # | mutation | detector |
|---|---|---|
| A | flip the sign of `gamma*` (`W = A exp(+γ κ)`) | `test_sign_adaptation_is_bidirectional_and_closed_form` |
| B | force `gamma = 0` (return the raw motif adjacency) | the same sign test; real-motif `gamma != 0` test |
| C | drop or add an edge while reweighting | `test_flow_keeps_the_support_and_is_deterministic`, real-motif support test |
| D | bypass the target SHA256/digest binding | `test_target_is_hash_bound_and_restandardises`, trainer `RF.TARGET_SHA256` check |
| E | remove the `gamma_max` cap or the `Var+1e-12` guard | bound test (`|γ κ| ≤ 3`) |
| F | re-run the SVD in the trainer | trainer source check + `PROVENANCE.json` diff (target loaded as a hash-bound file) |
