## #595 completed — gate A PASS, gate B FAIL

CurvHierCode exposes read-only code vectors and aligns 8/16/32 cumulative codebook prefixes
through the frozen shared head. The 3×3 gradient test confirms strict diagonal routing, and the
`#579` Ricci target is unchanged.

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 collision | `0.0362830` | `0.0684338` |
| Stage3 hits | **`2,545`** | **`2,288`** |
| Recall@10 | `0.1027369611` | `0.0923623446` |
| gate line | 2,481 (**+64**) | 2,468 (**−180**) |
| vs #593 / #591 / #579 | +8 / +41 / −65 | −57 / −69 / −78 |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/292/` | `r2:genrec/293/` |

The code path is correct, but it trades L1 for L2: B L1 first-failure is `11,494` (best in the
series) while L2 rises to `9,131` (`L2|L1 = 0.3123`). H1 is refuted; the residual bottleneck is
the L1→L2 allocation/decoder. Tests: 49+56 passed (1 skipped), two DDP smokes. No retry, seed,
ablation or reference retraining.

Evidence: `results/research/issue595/VERDICT.md`, `DIAGNOSIS.md`, `HYPOTHESES.json`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `PROVENANCE.json`.
