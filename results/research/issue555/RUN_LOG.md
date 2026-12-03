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
- [ ] Stage3
- [ ] Stage4/R2
- [ ] report/close

## Stage2 metrics
- L1/L2/L3 unique `255/256/256`, max buckets `159/191/98`; raw unique `9,628/9,922`.
- `l3_collision=0.02953034`, refinement gain `0.576894` bits.
- `l1_hard_er=17.28316`, `l1_pos=0.0919183`, `l1_neg=0.00531837`.
- target `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`.
- Stage3 started `2011726`, generation pending; layer record passed.
