# Issue #476 diagnosis

## Observation

The Issue reports R2 163 L2 codes with >=30 rows (183/251) and a strong
size × heterogeneity interaction:

| quadrant | rows | hit rate |
|---|---:|---:|
| large + consistent | 15,087 | 0.142 |
| large + heterogeneous | 3,721 | 0.020 |
| small + heterogeneous | 3,542 | 0.027 |
| small + consistent | 1,458 | 0.147 |

The target structural fact is that 181/183 L2 codes span multiple L1 parents.
Therefore L2 splitting must use the global L2 membership set; a per-L1-parent
split would be the wrong object.

## Actual initialization measurement

`results/research/issue476/init_evidence.json` (no training):

| quantity | value |
|---|---:|
| train rows | 9,892 |
| hetero median H | 0.9148550724637681 |
| min split size | 30 |
| eligible L2 codes | 25 |
| feasible splits | 17 |
| no-edge unsplittable | 8 |
| split-only centers | 273 |
| merge-only centers | 239 |
| both centers | 256 |
| duplicate pairs | 0 |
| min center distance | 0.005284149350809771 |
| L2 centers SHA-256 | `159afcc1d9aab65b395f35a931e3f0c8319660f64b7e145e7df60f0d0701cc71` |
| L1 centers SHA-256 | `cd9bd15810d07887b9a3988e1b9bba07a6750c3fabf616936cc616e0c84eec21` |

17 splits use 11 component cuts and 6 `fiedler_core` cuts. The 17 structural
merges record `x`, sizes and `ncut_before`; the maximum `x` is 1.0.

## Competing hypotheses

| ID | Hypothesis | Status | Evidence |
|---|---|---|---|
| H476-1 | L2 heterogeneity is the right trigger, not only L2 size | SUPPORTED as code-level observation | 25 eligible codes; 17 feasible splits |
| H476-2 | L2 codes are parent-local | REFUTED by Issue evidence | 181/183 cross L1 parents |
| H476-3 | Global L2 membership is used for split | RESOLVED | `global_members` regression test |
| H476-4 | Structural merge picks dense cross-edge pairs over close centers | RESOLVED | graphcut2/selector tests |
| H476-5 | L1 initialization is untouched by L2 split | RESOLVED | L1 weights equality test; L1 hash recorded |
| H476-6 | 256 unique centers are conserved | RESOLVED | 273 → 239 → 256; duplicate pairs 0 |
| H476-7 | Loss/gradient path is unchanged | RESOLVED | `loss_invariance.json` |
| H476-8 | Future L2 zero-hit share/Recall improves | UNTESTED | no training authorized |

## Six pre-training questions

1. **Problem?** L2 has large heterogeneous codes with low hit rate and most
   L2 codes cross L1 parents.
2. **Evidence?** Issue table and 181/183 cross-parent fact; global membership is
   the only valid object.
3. **Why this mechanism?** It changes only initial L2 centers; L1 and all
   training paths remain baseline.
4. **Difference from #471/#474?** The object is global L2 codes and the
   heterogeneity is measured by L3 residual assignments; not L1 size/hetero.
5. **Metric?** `hetero`/eligibility, global-member regression, K5 split, center
   conservation, zero path, loss/gradient, DDP; future ER/margins/zero-hit
   shares are documented but not run.
6. **If it fails?** A parent-local split, duplicate centers, changed L1 weights
   or loss divergence is an implementation defect; low future ER without those
   is a valid negative experiment.

## Known limitation

No Stage2/Stage3 is launched. The candidate remains queued; no Recall, L2
margin or zero-hit-share claim is made.
