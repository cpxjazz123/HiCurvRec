# Issue #903 RUN_LOG — K_geo v29 第二段全链实跑

Issue body sha256 `f525620cd4b9b0391748fc1fffa0fc78338c24cf706496b52c3bd31404c54797`.
Locked SHA `5d20730d4e`; tree zero-diff; GPUs 0–3 idle at start.
INFRA_MODE=FROZEN; one authorized full run (no ablation/tuning/seeds).

## Log

- 2026-12-08: frozen CONTRACT. Verified tree zero-diff vs 5d20730d4e, GPUs idle.

- 10:04 frozen CONTRACT; comment posted (https://github.com/cpxjazz123/HiCurvRec/issues/903#issuecomment-7498960327).
- 10:05:06 built target `graphwedge_geokernel_v29_coords.npz` sha `e01c8b9b…`; kernel min 0.4624/q50 1.0/max 2.2723.
- 10:05:30 sidecar `target_identity.json` + `TARGET_AUDIT.json`; locked files zero diff.
- 10:05:40 stage2_start -> run `stage2_27fcb23a43a942c9bc511ce07b433a7a`; smoke PASS (collision 0.0842).
- 10:07 full training complete (47.76 s, 1000 epochs), final collision 0.038198; SID sha `896ee096…`.
- 10:07 metrics + admission: allow=true, quant 0.108664, rank 9.1305; kernel drift 0.0.
- 10:08 stage3_start -> world=4, batch 1024/process, 150 epochs, seed 42, beam 20 (protocol ok).
- 10:21 training complete; same-run final test; hits@10 2,402, rank_mismatches 0.
- 10:31 Stage4 audit PASS (archive_ready, issues=[]), report `audit_20261207T233112Z.json`.
- 10:33 R2 upload -> `r2:genrec/441/` 52 files (six-piece complete; item_sids/ckpt/trace/table sha match local).
- 10:33 comparison table written; verdict FAIL vs 2,451 (-49), -171 vs v28.
