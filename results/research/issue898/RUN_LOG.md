# Issue #898 RUN_LOG — K_geo v27 第二段全链实跑

Issue body sha256 `e50379216e7557707136e7319f34985e8e883677aa8d70bdec6af03884abe082`.
Locked SHA `c564e27248`; tree clean; GPUs 0–3 idle at start.
INFRA_MODE=FROZEN; one authorized full run (no ablation/tuning/seeds).

## Log

- 2026-12-08: frozen CONTRACT. Verified tree zero-diff vs c564e27248, HEAD contains lock, GPUs idle.

## Results (2026-12-08)

- Target: `50f7af60…` / digest `982aabc0…`, valid 9913; kernel min/q50/max/mean = 0.4164/1.0000/1.6587/0.9549; enhanced=damped=50%.
- Stage2 `stage2_8edb83a8f09d46609a5b2c0009481ccd`: 4 GPU, per-rank 1024, global 4096, 1000 epochs, seed 42, 49.6 s;
  SID `8e2bd201…`; collisions 0.9759/0.3635/0.03991; occupancy 239/256/256; l1_hard_er 20.3362.
- Admission: allow=true (collision 0.03991; quant 0.122; rank 10.877; warnings only).
- Stage3: 4 GPU DDP, 150 epochs, seed 42, beam 20, 470.6 s; R@10 0.102414 (2,537 hits), R@5 0.081019,
  NDCG@10 0.075896; checkpoint `97de0c22…`; trace rank_mismatches=0.
- Stage4: PASS / archive_ready=true / issues=[]; audit `audit_20261207T221349Z.json`.
- R2: `r2:genrec/438/`, 51 files, six items complete.
- Paired: +86 vs 2451; +40 vs 2497; -74 vs 2611; -73 vs 2610; +444 vs 2093; -13 vs 2550; -29 vs 2566.
