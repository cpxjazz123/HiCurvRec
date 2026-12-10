# Issue #1031 run log

- Read #1031; locked SHA c8b1b8a7a5; order recip → m4 → wedge → ffl → m3.
- Stage2 recip: gate PASS, 1000 epochs; SID `b71918fb`, L3 0.044850, guard OK.
- Stage3 recip: gate PASS, COUNT_ONLY, hits@10 1,742.
- Negative vs Phase 1 (2,136) → stopped; m4/wedge/ffl/m3 not run.
- No Stage4/R2/replay; no repeat run.
