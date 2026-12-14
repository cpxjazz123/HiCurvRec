# Issue #1203 diagnosis

- `main()` was only indirectly tested through `build_payload`; an output-writing
  test was missing.
- The field `evaluation_edges_excluded_from_construction` actually counted
  evaluation keys removed from the *evaluation* set.
- The verifier's no-host branch existed but lacked a regression test for skipped
  count mismatch; the receipt log was stale relative to manifests.
- #1199 still presented its old k=5 result without an explicit superseded
  marker.

Evidence: `pytest_full.txt` (main write/SHA test), `pytest_reference.txt`,
`no_host_assets.txt`, `receipts_verify.txt`, and the updated builder/verifier
tests.
