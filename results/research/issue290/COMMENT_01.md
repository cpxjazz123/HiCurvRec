## #290 — checklist frozen, INFRA_MODE=FROZEN, training required, r48k2 identity verified

**Checklist**: 16 items frozen from the issue body (body sha256 `adb1078c8c…`) in
`results/research/issue290/RUN_LOG.md`; **INFRA_MODE=FROZEN** (the issue says verbatim
"单Agent，INFRA_MODE=FROZEN…不开发新公共infra"); **training required: YES** (the acceptance is P/N/C on a
re-exported Stage2 SID).

**r48k2 identity (C1)** — the restore is authentic, not a name-based reconstruction:
* the R2 bundle `results/research/issue139/_r2_download/57/` (source + SID + ckpt + recall) is
  byte-identical to the git tree `c268db1f3^:stage2_RQ-VAE/TIGER_r48k2_rq` (removed by c268db1f3);
  `train_rqvae.py` sha256 `d703b0c62d2406ed21975269c9201759f1d4f8ec41150363b15ef52e2e4afd0d`;
* SID sha256 `15011afdc98c03b1d5ee1d53fd856ad3f880b05d60ee800b7fe5b59a7c16ce03` (the issue's prefix;
  #276 SID_TABLE group 115, 4 sources, `collision_verified: true`), ckpt `a05b9223…`;
* recall@10 `0.06476435871098034`, n_eval 57,439 (`recall.json`);
* the loss's per-item curvature table `results/research/issue167/kappa.json` restored
  (sha256 `270b34f2…`, 24,556 items, mean_frozen 0.12096147922805969);
* the 19 sectional-curvature assets used by the study: all manifest hashes verified.

Evidence: `results/research/issue290/{RUN_LOG.md, IDENTITY_290.json, INFRA.md}`.
