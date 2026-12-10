# Issue #1042 verdict

PASS (first segment).

- TR-CBT scales only the four target coordinate blocks; graph/model/loss unchanged.
- Degenerate curvature/gamma returns the frozen target bitwise (tests).
- Scales bounded in [exp(-0.15), exp(0.15)]; Procrustes (scale-free) 0.000-0.133 ≤ 0.15.
- Targets recomputable and accepted by the motif target classes.
- Tests 50/45/45/47/44; 1-step CPU/CUDA, DDP/CUDA, model zero diff 20/20 pass.
- No Stage2/SID/Stage3/Stage4; second segment awaits separate authorization.
