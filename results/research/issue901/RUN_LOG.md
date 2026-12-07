# Issue #901 RUN_LOG — K_geo v28 第二段全链实跑

Issue body sha256 `e185ec687c8950fdc58e6058017b332561a0200da3ab673e50215a2367523bb4`.
Locked SHA `7e5d0decac`; tree zero-diff; GPUs 0–3 idle at start.
INFRA_MODE=FROZEN; one authorized full run (no ablation/tuning/seeds).

## Log

- 2026-12-08: frozen CONTRACT. Verified tree zero-diff vs 7e5d0decac, GPUs idle.

## Results (2026-12-08)

- Target: `c5554e3c…` / digest `0cfb39ae…`, valid 9913; kernel min/q50/max/mean = 0.4183/1.0000/1.7062/0.9510; enhanced=damped=50%.
- Stage2 `stage2_fb57b8ab69d54f9ba8868dd12d80a7ff`: 4 GPU, per-rank 1024, global 4096, 1000 epochs, seed 42, 51.1 s;
  SID `844b2b3a…`; collisions 0.9752/0.3581/0.036686; occupancy 246/254/256; l1_hard_er 20.5609.
- Admission: allow=true (collision 0.036686; quant 0.1253; rank 10.868; warnings only).
- Stage3: 4 GPU DDP, 150 epochs, seed 42, beam 20, 454.4 s; R@10 0.103867 (2,573 hits), R@5 0.081826,
  NDCG@10 0.076143; checkpoint `68a1eb21…`; trace rank_mismatches=0.
- Stage4: PASS / archive_ready=true / issues=[]; audit `audit_20261207T224849Z.json`.
- R2: `r2:genrec/440/`, 52 files, six items complete.
- Paired: +122 vs 2451; +76 vs 2497; +36 vs 2537; -38 vs 2611; -37 vs 2610; +480 vs 2093; +23 vs 2550; +7 vs 2566.
