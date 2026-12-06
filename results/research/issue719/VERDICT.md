# Issue #719 verdict — baseline calibration

## Acceptance

| item | requirement | actual | verdict |
|---|---|---|---|
| baseline source identity | critical files/target match R2 206 | all match; one test-file archive difference recorded | PASS |
| three full runs | Stage2 → Stage4 → R2 each | r1/r2/r3b complete, each Stage4 PASS and R2 entry | PASS |
| range | min/median/max | 2,104 / 2,227 / 2,372 | PASS |
| raw #500 | disclose only | 2,132, excluded | PASS |
| baseline_ref | three-run maximum | **2,372** | PASS |
| S(recip) | baseline_ref + 30 | **2,402** | PASS |
| #716 recheck | 2,115 vs new S | **2,115 < 2,402** | FAIL (valid negative) |
| #710 | record only | 2,105 | PASS |
| span handling | record if >150 | **268**, recorded as provisional gate | PASS |

## Interpretation

The single-run 2,132 baseline was low. The three complete baseline runs span
268 hits, so the old gate was not a stable calibration. Following the issue,
`baseline_ref=2,372` and `S(recip)=2,402`. #716's 2,115 is far below the new gate,
so the recip expert does not pass and the next step is a new recip expert
mechanism Issue.

No candidate was retrained; the exception is limited to the three frozen
baseline runs. R2 entries: `r2:genrec/376/`, `377/`, `378/`.
