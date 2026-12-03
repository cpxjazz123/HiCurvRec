# Issue #560 run log — HierCurvPrefixRQ

## Mode
`FROZEN`: only the candidate mechanism, its dedicated tests and this evidence directory
change.

## Checklist
- C1 provenance; copy from `graphcoord/TIGER_2018_graphwedge_rq`; core byte-identical.
- C2 expose `s1/s2/s3`; add `iso_geodesic_prefix_loss`; target sidecar.
- C3 zero-curvature/prefix identity/prefix gradient/mutation tests and four-rank smoke.
- C4 target identity/coverage and `c*/s*` audit.
- C5 four-card Stage2, 1000 epochs, seed 42; SID and prefix audit metrics.
- C6 SID admission gate.
- C7 four-card Stage3, 150 epochs, beam 20; same-run trace.
- C8 Stage4 PASS and R2 six-piece archive.
- C9 report and phase-one gate decision.

## Status
- [x] issue read; FROZEN; diagnosis/hypotheses/six questions
- [x] candidate/target created; prefix API and hierarchical loss implemented
- [x] 62 tests pass; four-rank smoke
  `DDP_OK world=4 loss=1.91750371 coord=0.00997166 HEAD_MOVED=True ENC_MOVED=True head_diff=0.000000000000`
- [x] Stage2 `stage2_8efd88fc7ed84d4ab29c7802cafa7624`: 1000 epochs, 4 ranks,
  collision `0.02892562`, SID `2652a66b...a325`, `quant_error=0.12162140`,
  `effective_rank=3.51480`, audit_loss `0.09433397`, swap `3.36319e-05`.
- [x] SID gate `allow=true`; collision `0.02882483`; quant_error warning `0.1216`.
- [x] Stage3 `Dec-03-2026_20-13-09`: **2,242 hits / R@10 0.09050541 / R@5
  0.07266268**; graphwedge 2,451 -> **−209**; gate A (≥2,481) not met.
  150 epochs, four ranks, beam 20; `rank_mismatches=0`.
- [x] Stage4 `PASS`, `archive_ready=true`, `issues=[]`:
  `audit_20261203T092218Z.json`.
- [x] R2 `r2:genrec/251/`, 53 files, ledger key `251`.
- [x] report/close: `VERDICT.md`; negative, fault-free.

## Stage2 metrics
- occupancy `[255,255,256]`; max buckets `156/152/77`; raw unique `9,635/9,922`;
  distinct L2/L3 `7,449/9,636`; refinement gain `0.541784` bits.
- `l1_hard_er=14.4672364`, P `0.07787018`, N `0.00538252`, `er=14.4672364`.
- `quant_error=0.12162140` (warning above 0.100), `effective_rank=3.51480`;
  `audit_loss=0.09433397`, `audit_swap_delta=3.36319e-05`,
  `head_max_rank_diff=0.0`.
- prefix audit losses `[0.10297623, 0.09444464, 0.09166382]` for `s1/s2/s3`;
  prefix swap deltas `[3.46676e-05, 3.34084e-05, 3.34755e-05]`.
- target `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`; coverage `0.9990929`.
