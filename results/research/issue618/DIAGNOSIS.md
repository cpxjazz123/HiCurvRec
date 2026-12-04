# Issue #618 diagnosis (A2, enhance-only)

## Result
- `graphwedge` Stage2 collision `0.030034`; SID gate pass.
- Stage3 `2,462 / 24,772` hits (`R@10=0.099386`), below gate A `2,481`.
- vs no-kernel #501 `2,451`: +11 hits.
- vs decay-only A1 #616 `2,441`: +21.
- vs full #579 `2,610`: -148.

## 2x2 decomposition
`(0,0)=2,451`, `(hyp,0)=2,441`, `(0,enh)=2,462`, `(hyp,enh)=2,610`.
Single-kernel gains are tiny/negative (-10 and +11); the dual-kernel gain is
+159, so the interaction is strongly super-additive (+158 beyond the sum).
The spherical kernel alone also improves L3 (`956` first loss) and full-SID
(`674`), but L1 worsens to `12,531`.
First loss: L1 `12,531`, L2 `8,149`, L3 `956`, full SID `674`.

No graphm3 run: experiment scoped to graphwedge.
