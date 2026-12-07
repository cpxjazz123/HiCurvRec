# ARTIFACT_FINAL_INDEX — K_geo v23 final artifact index

Repo SHA `1b5722b17c1307189ef6e885c9eb6032e8a7f6b5`

## Verifier and sign-off entry points

| artifact | path | status |
|---|---|---|
| AE final verification (16 suites, 62/62 passed) | `results/research/issue883/AE_VERIFY_FINAL_REPORT.json` | AE_FINAL_READY = true |
| Final sign-off | `results/research/issue882/FINAL_SIGNOFF_V23.json` | FINAL_SIGNOFF_PASS = true |
| Release manifest (379 files) | `results/research/issue880/RELEASE_MANIFEST_V23.json` | digest `b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b` |
| Artifact README | `results/research/issue878/README_V23_ARTIFACT.md` | one-command verification and materials map |
| Final manifest (this index) | `results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json` | 422 files, digest `6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543` |

## Five-motif final arms and R2

| motif | arm | hits@10 | R2 |
|---|---|---:|---|
| wedge | `stage2-RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq` | 2497 | `r2:genrec/428/` |
| m4 | `stage2-RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq` | 2372 | `r2:genrec/425/` |
| m3 | `stage2-RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq` | 2414 | `r2:genrec/431/` |
| recip | `stage2-RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq` | 2289 | `r2:genrec/432/` |
| ffl | `stage2-RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq` | 2292 | `r2:genrec/433/` |

## Final manifest

- files: **422**, bytes: **6,718,682**;
- final_release_tree_digest: `6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543`;
- #880 subset: 379 files, digest `b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b`, subset_consistent = true.

Scope: five K_geo v23 motif code trees + every paper/AE file under issue855..883 with suffixes `.py .tex .pdf .png .md .json`; caches and `.aux/.log/.out/.pyc` excluded.
