# Issue #616 diagnosis (A1, decay-only)

## Result
- `graphwedge` Stage2 collision `0.037795`; SID gate pass.
- Stage3 `2,441 / 24,772` hits (`R@10=0.098539`), below gate A `2,481`.
- vs no-kernel #501 `2,451`: **-10 hits**.
- vs full dual-kernel #579 `2,610`: **-169 hits**.

## 2x2 decomposition
`#501 (0,0) = 2,451` -> A1 `(hyp,0) = 2,441` -> full `(hyp,enh) = 2,610`.
The hyperbolic decay alone is slightly worse than the Euclidean baseline; the
spherical enhancement contributes `+169` marginal hits on top of it. The two
kernels are strongly super-additive relative to the no-kernel baseline
(`+159` total vs `-10 + 169`).
First loss: L1 `12,351`, L2 `7,692`, L3 `1,520`, full SID `768`.

No graphm3 run: this experiment is scoped to graphwedge.
