# Issue #705 run log

- Candidate `stage2_RQ-VAE/TIGER_2018_graphffl_maglap_rq` copied from the frozen
  `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`; only `ARM_NAME` changed.
- Mechanism `model/maglap.py`: P=D^-1 B, S=(P-P^T)/4, theta=2*pi*q*S, q=1,
  H=A*exp(i theta), L=D-H; 16 complex eigenvectors -> 32 real coordinates.
- Candidate tests: 43 passed (6 maglap analytic/reference/phase tests plus
  gradient and trainer-wiring checks).
- Real embedding: 9,922 x 32, finite, deterministic; ~286 s on the CPU host.
- Stage2: pending.
- Stage2 R0 `stage2_e5461d7c8b3749d18e5a345e0e911727` completed but exposed an
  implementation fault: unclipped standardised magnetic coordinates reached
  |coord| <= 86 and the graph loss diverged to 1e18 during the ramp. This is an
  implementation error, not a scientific result; the SID is discarded.
- Fix: clip standardised magnetic coordinates to [-5, 5] before mixing; the
  44-test suite passes. A fresh Stage2 run will be the official one.
- Stage2 R1 `stage2_af9c6aa0e28141aaa5564aab8c8744cb` blew up at the first
  nonzero graph weight (1e28): the DDP broadcast modified temporary tensors, so
  ranks 1-3 kept uninitialised `_mag_coords_np` memory. This is a second
  implementation fault; fixed by broadcasting and using `mag_coords` itself.
- Stage2 official `stage2_e03b2c337d834325a09b64f1a9012310`: 1000/1000 epochs,
  82.5 s after the 286 s embedding; graph loss stable (max 3.1e-4 at weight 0.02).
  Final SID `b04702e1…`, L3 collision 0.0342673, l1_hard_er 8.63818,
  9582 distinct trigrams; effective rank 1.553, quant error 0.0608.
- Stage3 started with this SID; 150 epochs, beam 20.
- Stage3 `Dec-06-2026_10-04-27`: 150/150, beam 20, **2,166 / 24,772**
  (R@10 0.0874374294); paired vs #700 R3: -158 (344 gained, 502 lost).
- Stage4 `audit_20261205T231416Z`: PASS, archive_ready=true, issues=[].
- R2: **r2:genrec/372/**, 49 files.
- Verdict: negative; H1 refuted, H0 supported. Magnetic phase target does not
  beat S(ffl)=2,354.
