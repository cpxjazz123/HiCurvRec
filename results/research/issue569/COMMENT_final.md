## #569 completed — graphm3 migration is gate-clean but fails gate B

The unchanged MultiScaleCurvKernelRQ migrated to `graphm3` with zero
implementation defects and completed the full chain, but the recall result is
negative:

| item | value |
|---|---:|
| Stage2 gate | `allow=true` |
| SID SHA256 | `b828fda158048975865826b04e01d2b315673dc0cdcd83dbe9555acea61bf563` |
| collision | `0.0766982463` |
| L1 / L2 / L3 unique | `252 / 256 / 256` |
| Stage3 hits / Recall@10 | **`2,361` / `0.0953092201`** |
| Stage3 Recall@5 | `0.0762554497` |
| vs #488 graphm3 (2,468) | **−107** |
| vs #551 curvdiff_m3 (2,289) | +72 |
| vs base_rq | +268 |
| vs R2 163 | −189 |
| vs R2 123 | −205 |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/256/` |

**Phase-A gate B fails:** candidate `2,361 < 2,468`, a regression of 107 hits.
H36 is refuted; the failure is a cross-motif quality regression, not a collapse
or an implementation defect. No retry, seed, ablation, or reference retraining
was performed.

Evidence: `results/research/issue569/VERDICT.md`,
`results/research/issue569/stage3_analysis.json`,
`results/research/stage4/audits/audit_20261203T133708Z.json`.
