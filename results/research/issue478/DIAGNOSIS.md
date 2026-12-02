# Issue #478 diagnosis

## Defect

#476 selected 25 L2 codes by `hetero >= median` and size>=30. Of these, 8 had
zero internal edges and were written to `unsplittable`; they were also the most
heterogeneous group (hetero 0.921–1.000). The mechanism therefore avoided the
target population instead of processing it.

## Fix and measured coverage

`results/research/issue478/init_evidence.json`:

| quantity | value |
|---|---:|
| eligible | 25 |
| eligible members | 948 |
| fiedler/component splits | 17 |
| fiedler members | 668 |
| structureless_kmeans splits | 8 |
| structureless members | 280 |
| skipped | 0 |
| split-only centers | 281 |
| merge-only centers | 231 |
| both centers | 256 |
| duplicate pairs | 0 |
| min center distance | 0.0052841487467273325 |
| L2 centers SHA | `6c7cb2791e566c41d10a413ef8eb59ceacee126564373124d6f4e4a30375a11a` |

The structureless codes are exactly `[2,8,48,50,74,82,182,218]`, all with
`projected_edge_density=0`. `fiedler + structureless + skipped = 25`;
`668 + 280 + 0 = 948` members.

## Competing hypotheses

| ID | Hypothesis | Status | Evidence |
|---|---|---|---|
| H478-1 | Zero-edge eligible codes are the most heterogeneous and must not be skipped | SUPPORTED | 8 codes, hetero 0.921–1.000 |
| H478-2 | A deterministic 2-means fallback covers them | RESOLVED | `structureless_kmeans` tests; coverage receipt |
| H478-3 | Fallback changes the structural merge policy | REFUTED | merge selector unchanged; 25 density merges |
| H478-4 | 256 unique centers remain | RESOLVED | 281→231→256, duplicates 0 |
| H478-5 | L1 initialization changes | REFUTED | L1 equality test; L1 SHA recorded |
| H478-6 | Loss/gradient path changes | REFUTED | `loss_invariance.json` |
| H478-7 | Future L2 zero-hit/ER/margin improves | UNTESTED | no training |

## Six pre-training questions

1. **Problem?** The eligible set and the processed set differed by the 8
   zero-edge, maximally heterogeneous codes.
2. **Evidence?** #476 receipt and the reproduction above.
3. **Why this fix?** A 2-means fallback keeps the target code coverage while
   leaving graph-cut codes on the normalized-cut path.
4. **Difference from #476?** Only zero-edge eligible codes change branch;
   merge policy and all training/loss paths are unchanged.
5. **Metric?** Coverage sum, branch mode, determinism, center count, L1
   equality, loss/gradient and DDP; future ER/margins/zero-hit are documented
   but not executed.
6. **If it fails?** Missing coverage, duplicate centers or changed L1/loss is
   an implementation defect; a future low ER without those is a valid negative
   experiment.

## Known limitation

No training is launched. No L2 zero-hit/ER/margin claim is made.
