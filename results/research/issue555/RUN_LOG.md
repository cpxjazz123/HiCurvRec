# Issue #555 run log — CurvAlignDiffRQ

## Mode
`FROZEN`: only the candidate mechanism, its tests and this evidence directory change.
The #501 graphwedge baseline, public Stage2/Stage3 infra and assets are read-only.

## Checklist
- C1 provenance, copy from `graphcoord/TIGER_2018_graphwedge_rq`, byte-identical core.
- C2 `GeoTarget`/`geodesic_coordinate_loss`; target sidecar.
- C3 gradcheck, zero-curvature equivalence, geometry invariants, synthetic probes,
  mutation, four-rank smoke with HEAD_MOVED/ENC_MOVED/head_diff.
- C4 real target coverage and raw/isotropic audit; `c*/s*`.
- C5 Stage2 four-card 1000 epochs, seed 42; SID/audit metrics.
- C6 SID gate.
- C7 Stage3 four-card 150 epochs, beam 20, same-run trace.
- C8 Stage4 PASS and R2.
- C9 report and close; gate A >= 2,481 else record negative.

## Status
- [x] issue read, FROZEN, diagnosis and six questions
- [x] candidate/target/tests: 56 passed; `DDP_OK ... HEAD_MOVED=True ENC_MOVED=True head_diff=0.000000000000`
- [x] Stage2 `stage2_fd0f966353a2434384aaa16d47c0c28a`: collision `0.02953034`,
  SID sha `06b21029...b76cf`, audit_loss `0.0806784`, swap `3.574e-05`,
  head_max_rank_diff `0.0`, coverage `0.9990929`, `export differing_items=0`
- [x] Stage3 `Dec-03-2026_18-49-33`: 2,378 hits / R@10 `0.0959954788` / R@5
  `0.0765380268`; graphwedge 2,451 -> **-73**; gate A (>= 2,481) not met.
  `rank_mismatches=0`; 150 epochs, four ranks, beam 20.
- [x] Stage4 `PASS`, `archive_ready=true`, `issues=[]`:
  `audit_20261203T080123Z.json`.
- [x] R2 `r2:genrec/248/`, 52 files, ledger key `248`.
- [x] report/close: `VERDICT.md`; negative, fault-free.

## Stage2 metrics
- L1/L2/L3 unique `255/256/256`, max buckets `159/191/98`; raw unique `9,628/9,922`.
- `l3_collision=0.02953034`, refinement gain `0.576894` bits.
- `l1_hard_er=17.28316`, `l1_pos=0.0919183`, `l1_neg=0.00531837`.
- target `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`.
- Quantisation diagnostics: `quant_error=0.1063748794` (above 0.100 band),
  `effective_rank=10.4784617` (above 8.0); gate `allow=true` on collision.
- Stage3 first failures: L1/L2/L3/4th `12,335 / 8,939 / 525 / 595`; conditional
  L2|L1 `0.2812575`, L3|L2 `0.8499142`, full|L3 `0.7998655`;
  `er=17.2831575`.
- Paired vs graphwedge: 408 gained / 481 lost; vs graphm3 489 / 579;
  vs graphm4 516 / 444; vs R2 163 428 / 600; vs R2 123 627 / 815.
- Stage3 run `2011726`, generation `Dec-03-2026_18-49-33`; layer record passed.
