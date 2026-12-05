# Issue #700 run log

- 2026-12-06: issue read; mode FROZEN (calibration only).
- Preflight source hashes vs R2 entry 205: `graphffl.py` e9df67f3…, `train_rqvae.py`
  99b86094…, `model/__init__.py` a6360fa8…, `model/layers.py` 54b474ee…,
  `model/model.py` 34a61543…, `model/utils.py` a471b26d… — all match.
- FFL target `results/research/issue498/motif_ffl_coords.npz` =
  35653c73…, matches `graphffl.TARGET_SHA256`.
- GPUs 0–3 idle (L40S, 46 GB each). No Stage2/Stage3 process live.
- Frozen config: Stage2 1000 epochs, world size 4, global batch 4096, seed 42;
  Stage3 150 epochs, beam 20.
- R1 Stage2 `stage2_b9ae1f74cdab4279b444c6b1e1fe762c`: 1000/1000 epochs, 48.6 s,
  SID `14d0b034…`, collision 0.0684338, l1_hard_er 15.04652, 9243 distinct trigrams.
- R1 Stage3 started 08:38:32 (4-rank DDP, beam 20); cold torchrun import observed.
- R1 Stage3 `Dec-06-2026_08-42-58`: 150/150 epochs, 4 ranks, beam 20;
  R@10 0.09312933957694171, **2,307 / 24,772**.
- R1 Stage4 `audit_20261205T215141Z`: PASS, archive_ready=true, issues=[].
- R1 R2: **r2:genrec/369/** (six pieces, ledger key `…/14d0b034de6d@…`).
- R2 Stage2 `stage2_74ab2f0695614004a22d49e10d33c4cb`: 1000/1000 epochs, 89.7 s.
  Trainer-side SID `a9125e98…`; export policy rewrote from checkpoint on Stage3 start,
  final SID `8359ad4d…`, collision 0.0777061, l1_hard_er 13.37956.
- Note: the first Stage3 start raced the export rewrite and was refused with
  "manifest describes a different SID table"; after the rewrite completed the gate
  passed and the record was recomputed on the final SID. R3 will wait for manifest
  consistency before reading metrics.
- R2 Stage3 `Dec-06-2026_08-57-46`: 150/150, **2,206 / 24,772**
  (R@10 0.08905215565961569).
- R2 Stage4 `audit_20261205T220602Z`: PASS, archive_ready=true, issues=[].
- R2 R2: **r2:genrec/370/**.
- R3 Stage2 `stage2_672760800f0c42209eba032da68aaee7`: 1000/1000, 68.3 s.
  Trainer SID `86f49023…`; export rewrite `defd35dc…`, collision 0.0781093,
  l1_hard_er 14.31701. Manifest consistency awaited before metrics.
- R3 Stage3 `Dec-06-2026_09-10-38`: 150/150, **2,324 / 24,772**
  (R@10 0.09381559825609559).
- R3 Stage4 `audit_20261205T221833Z`: PASS, archive_ready=true, issues=[].
- R3 R2: **r2:genrec/371/**.
- Calibration: min 2,206 / median 2,307 / max 2,324; baseline_ref=2,324;
  S(ffl)=2,354. #683=2,321 fails by 33.
- Protected-infra snapshot before/after: no changes (`infra_drift.json`, ok=true).
