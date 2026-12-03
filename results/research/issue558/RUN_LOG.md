# Issue #558 run log — IsoGeoAlignRQ

## Mode
`FROZEN`: only the candidate mechanism, its dedicated tests and this evidence directory
change. #501 `graphwedge`, public Infra, `assets/` and `tools/iteration/` are read-only.

## Checklist
- C1 provenance; copy from `graphcoord/TIGER_2018_graphwedge_rq`; core byte-identical.
- C2 `iso_geodesic_coordinate_loss` with block-RMS projection; target sidecar.
- C3 gradcheck, radial invariance, zero-curvature, geometry/mutation and four-rank smoke.
- C4 target identity/coverage; `c*/s*` and held-out audit.
- C5 four-card Stage2, 1000 epochs, seed 42; SID and quantisation metrics.
- C6 SID admission gate.
- C7 four-card Stage3, 150 epochs, beam 20; same-run trace.
- C8 Stage4 PASS and R2 six-piece archive.
- C9 verdict, paired/first-failure report, phase-one gate decision.

## Status
- [x] issue read; FROZEN; diagnosis/hypotheses/six questions
- [x] candidate created; target copied from the #550/#555 deterministic source
- [x] 57 tests pass; four-rank smoke
  `DDP_OK world=4 loss=1.63238156 coord=0.00990354 HEAD_MOVED=True ENC_MOVED=True head_diff=0.000000000000`
- [x] Stage2 `stage2_5199592fe6694d4c87067f6f295aed34`: 1000 epochs, 4 ranks,
  collision `0.04364040`, SID `d720102b...1fae`, `quant_error=0.09455634`,
  `effective_rank=3.07402`, audit_loss `0.09473132`, swap `3.68580e-05`.
- [x] SID gate `allow=true` (collision `0.04364040` < 0.40; no warnings).
- [x] Stage3 `Dec-03-2026_19-31-57`: **2,317 hits / R@10 0.09353302 / R@5
  0.07480220**; graphwedge 2,451 -> **−134**; gate A (≥2,481) not met.
  150 epochs, four ranks, beam 20; `rank_mismatches=0`.
- [x] Stage4 `PASS`, `archive_ready=true`, `issues=[]`:
  `audit_20261203T084158Z.json`.
- [x] R2 `r2:genrec/249/`, 52 files, ledger key `249`.
- [x] report/close: `VERDICT.md`; negative, fault-free.

## Stage2 metrics
- occupancy `[252,251,256]`; max buckets `152/207/89`; raw unique `9,489/9,922`;
  distinct L2/L3 `6,835/9,489`; refinement gain `0.700015` bits.
- `l1_hard_er=15.4790763`, P `0.09054578`, N `0.00584956`, `er=15.4790763`.
- `quant_error=0.09455634` (inside 0.035–0.100 band), `effective_rank=3.07402`
  (below 8.0), `head_max_rank_diff=0.0`.
- target `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`; coverage `0.9990929`.
- Stage3 first failures: L1/L2/L3/4th `12,044 / 9,140 / 598 / 673`;
  conditional L2|L1 `0.2818982`, L3|L2 `0.8333333`, full|L3 `0.7749164`;
  `er=15.47908`.
- Paired vs graphwedge: 421 gained / 555 lost; vs #555 411 / 472;
  vs graphm3 419 / 570; vs graphm4 485 / 474; vs R2 163 365 / 598;
  vs R2 123 611 / 860.
- Stage3 run `2655761`, generation `Dec-03-2026_19-31-57`.
