# Issue #449 diagnosis

## Observation

The candidates declared a curvature-gain target but the loaders could accept the
old `issue378` target. The old target's graph construction truncated one-/two-hop
contributions, so two products with the same 1-hop value could receive equal target
values. An earlier Stage3 run (R2 `123`, result `dcb68899`) used SIDs built from
that target and is mechanism-inactive.

## Competing explanations

| ID | Explanation | Status | Evidence |
|---|---|---|---|
| H1 | The target identity was not bound to the declared rule, and the old 1-hop/2-hop truncation erased product differences | RESOLVED | `graphcoord.py` identity validation; `test_target_identity.py`; `test_graphcoord_known.py::test_two_products_with_equal_one_hop_are_distinct` |
| H2 | The candidates used the wrong item order or hash | REFUTED | declared SHA/digest/rule equality tests pass |
| H3 | The old Stage3 result is still valid evidence | REFUTED | `IDENTITY_INVALID.json`; R2 archive is retained only as diagnostic |

## Fix

- `GraphTarget` requires a declared identity (`path`, `sha256`, `content_digest`,
  `rule_id`), rejects the old fallback path, and compares loaded arrays to the
  declared arrays.
- The metrics scripts bind `graph_target` to that identity.
- Old evidence is marked `IDENTITY_INVALID.json`; old metrics are not rewritten.
- `build_curv_target.py` metadata now records `weights=edge_w[keep]`, matching code.

## Evidence

- graphpos/graphprune tests: 34 and 29 passed; `test_target_identity.py` 5 passed each;
  `test_graphcoord_known.py` 9 passed each.
- `IDENTITY_INVALID.json`; old `stage2_metrics` untouched.
- No new Stage3 was run: the old run is invalid by construction and cannot promote.
