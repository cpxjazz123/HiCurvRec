# Issue #1160 check log

| check | evidence | result |
|---|---|---|
| forbidden selection-distance term removed | `V61_HYPOTHESIS.md` §7 | no distance-plus-curvature term |
| Sinkhorn unchanged | hypothesis §7.3 | native cost matrix unchanged |
| fixed eta | hypothesis §7.1 / JSON | closed form, constant branch eta=0 |
| fixed t | hypothesis §7.2 / JSON | `1/lambda_max(L(0))`, empty guard |
| fixed kernel | hypothesis §7.3 / JSON | `K=64`, tol `1e-10` |
| zero flow | `zero_flow_check.py` | three cases `array_equal=true`, max diff `0.0` |
| G1-G4 retained | hypothesis §3-§6 | present |
| training | none | no Stage2/SID/Stage3/Stage4/R2 |
