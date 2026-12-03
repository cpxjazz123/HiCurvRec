## #587 completed — gate A FAIL, gate B not run

The missing `/RANK` in `s_iso` is confirmed and repaired.

| item | graphwedge (A) |
|---|---:|
| Stage2 collision | `0.0442451119` |
| s_iso | `0.0049658870` |
| mean column variance | `1.0` |
| Stage3 hits | **`2,411`** |
| Recall@10 | `0.0973276280` |
| gate line | 2,481 (**−70**) |
| vs #586 / #501 / #579 | +71 / −40 / **−199** |
| Stage4 | `PASS` |
| R2 | `r2:genrec/282/` |

The repair raises #586 from 2,340 to 2,411 and lowers collision from 0.0855 to
0.0442, but does not reach 2,481 or the #579 level (2,610).  Gate A fails, so
gate B was not run; the graphm3 v2 target was built and unit-tested but not
trained.

No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue587/VERDICT.md`, `DIAGNOSIS.md`,
`stage3_analysis.json`, `PROVENANCE.json`.
