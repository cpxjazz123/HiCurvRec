# Issue #868 REPORT — external reference provenance

## 1. Method

For each of the five issues, the Stage3 analysis reference blocks were enumerated; each referenced
arm/generation was resolved to its `test_final.json`, re-read, and checked for hits@10 = round(R@10 ×
n_eval) and R@10 equality. The SID SHA-256 and path were taken from the artifact; the R2 number from
`issue139/r2_ledger.json` when the SID is archived. A `main_table_crosscheck` block asserts equality
with `issue857 MAIN_TABLES.json` (baseline seeds and means, Stage-1, best historical, base_rq, R2
163/123).

## 2. Result

60 references, all verified; the markdown table exposes role, issue, arm, generation, hits, R@10,
SID SHA, R2 and the artifact path for every number cited in the paper tables.

## 3. Verdict

Every external number in the paper now has a one-hop path to its original log/ledger; the provenance
test is 3 passed.
