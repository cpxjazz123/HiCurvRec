# Issue #562 run log — CurvQuantRQ

## Mode
`FROZEN`: only the candidate mechanism, its dedicated tests and this evidence directory
change.

## Checklist
- C1 provenance; copy from `graphcoord/TIGER_2018_graphwedge_rq`; core byte-identical.
- C2 endogenous curvature selection/residual + alpha parameter + #501 Euclidean readout.
- C3 zero-curvature/geometry/gradient/mutation tests and four-rank smoke.
- C4 target identity/coverage and curvature diagnostics.
- C5 four-card Stage2 1000 epochs, seed 42; SID and curvature metrics.
- C6 SID admission gate.
- C7 four-card Stage3 150 epochs, beam 20; same-run trace.
- C8 Stage4 PASS and R2 six-piece archive.
- C9 report and phase-one gate decision.

## Status
- [x] issue read; FROZEN; diagnosis/hypotheses/six questions
- [x] candidate created; endogenous curvature quantizer implemented
- [x] 41 tests pass; four-rank smoke
  `DDP_OK world=4 loss=1.93894541 coord=0.01890570 ALPHA_MOVED=True alpha_max_rank_diff=0.000000000000`
- [x] Stage2 `stage2_85da1fe687844fdfb4c712ff35b828c4`: 1000 epochs, 4 ranks;
  final collision `0.96079419`; L1/L2/L3 unique `1/35/102`; alpha
  `[1.29761,1.35472,1.30583,1.31523]`; curvatures
  `[0.68889,0.70013,0.69057,0.69248]`; alpha_max_rank_diff `0.0`.
- [x] SID gate **REJECTED**: `allow=false`, three-level collision `0.96049184`
  (limit 0.40), quant_error/effective_rank not measured because the gate stopped first.
- [ ] Stage3 — **not run** (the issue prohibits bypassing the SID gate)
- [ ] Stage4/R2 — **not run** (requires Stage3)
- [x] report/close: `VERDICT.md`; negative gate-rejection result.
