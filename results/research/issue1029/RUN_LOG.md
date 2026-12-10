# Issue #1029 run log

- Read #1029; locked SHA dec5ea36a8; order recip → m4 → wedge → ffl → m3.
- Phase 4 entry check initially failed: the saved target lacked the Phase 1
  provenance scalars and its `content_digest` used Phase 4 metadata instead of the
  Phase 1 digest convention. Fixed as entry plumbing (carry scalars, digest with
  Phase 1 scalars), added a target-class load test; suites 50/52/55/70/50 passed.
- Stage2 recip: determinism gate PASS, 1000 epochs, SID `889b5e32`, L3 0.041725,
  capacity guard OK.
- Stage3 recip: determinism gate PASS, COUNT_ONLY test, hits@10 1,786.
- Negative vs Phase 1 (2,136) → stopped; m4/wedge/ffl/m3 not run.
- No Stage4/R2/replay; no repeat run.
