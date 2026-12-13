# Issue #1145 - metadata correction note

`results/research/issue1144/PAIRSWAP_PRIOR.json` was forked from the #1143
diagnostic and its metadata still says:

- `"issue": 1143`
- `"schema": "genrec.issue1143.pairswap/1"`

The numeric result, paths, pins and conclusion are #1144 evidence; the `issue`
field is a copy artifact. The frozen #1144 evidence is **not mutated** here
(immutability/audit trail). The machine contract records the discrepancy and
requires consumers to key off the path/`schema` and the `retrieval_rerank`
contract, not the stale field. A future evidence-repair issue may patch the
field and update `SOURCE_MANIFEST.json`; that is outside #1145's documentation
scope.
