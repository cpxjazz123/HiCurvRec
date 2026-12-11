# Issue #1053 mutation record

The gate has no learnable parameters; the mutations target the decision logic
and the spectral signal. Each mutation was applied by `pytest` monkeypatch and
the test asserts that the unmutated production call returns the expected OFF
reason while the mutated call changes the decision. All five were caught by the
named assertion; no test relies on a crash.

| id | mutation | expected production decision | expected mutated decision | catching test / assertion |
|---|---|---|---|---|
| M1 | `CONDITION_NUMBER_MAX = 100.0` | OFF `condition_number_above_max` for cond 1.5 | ON | `test_mutation_condition_threshold` — first assert is the reason, second is `activate is True` |
| M2 | `COVERAGE_MIN = 0.0` | OFF `coverage_below_min` for coverage 0.2 | ON | `test_mutation_coverage_threshold` — same two-step assertion |
| M3 | remove the `mechanism_not_wired` check (force `mechanism_wired=True`) | OFF `mechanism_not_wired` | ON | `test_mutation_mechanism_check` — mutated wrapper returns ON for `mechanism_wired=False` |
| M4 | `EFFECTIVE_RANK_MIN = 0.0` | OFF `effective_rank_below_min` for er 1.0 | ON | `test_mutation_effective_rank_threshold` |
| M5 | `CURVATURE_NORM_MIN = 0.0` | OFF `zero_curvature` for norm 0 | ON | `test_mutation_curvature_norm_threshold` |

## Formula mutation (independent reference)

A change from `effective_rank = (Σλ)²/Σλ²` to `Σλ/Σλ²` (or a different energy
normalization) is caught by `test_signals_match_independent_reference`, which
compares the production SVD path against the Gram-matrix eigendecomposition in
`gate_reference.py` at `rel=1e-9, abs=1e-12`. This is the structural/numerical
mutation class, separate from the threshold mutations M1–M5.

## Why this is enough for the gate

- The gate's observable contract is a decision and a bitwise OFF target, not a
  gradient. There is no parameter-update path to mutate.
- The five threshold mutations cover the OFF reasons that can silently flip a
  candidate from OFF to ON.
- The reference comparison covers the spectral signal that feeds the condition
  and effective-rank checks.
- The OFF bitwise tests cover the target path; a mutation that added arithmetic
  to `off_target` would fail `test_off_target_bitwise_all_five` or the digest
  assertion.
