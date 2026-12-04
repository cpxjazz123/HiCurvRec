# Issue #618 verdict - A2 enhance-only

## Result: gate A FAIL; strong super-additivity confirmed

| config | kernels | hits | R@10 |
|---|---|---:|---:|
| #501 | none | 2,451 | 0.098942 |
| A1 #616 | hyp only | 2,441 | 0.098539 |
| A2 #618 | enh only | 2,462 | 0.099386 |
| #579 | hyp + enh | 2,610 | 0.105361 |

- Stage2 collision `0.030034`; Stage4 `audit_20261204T083404Z` PASS;
  R2 `r2:genrec/319/`.
- Neither kernel alone reaches gate A (+/-11); the pair adds +159 with a +158
  interaction term, so the gain is genuine synergy, not a single-kernel effect.
