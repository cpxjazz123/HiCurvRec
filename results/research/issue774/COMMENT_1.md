## Pre-Stage3 evidence — C1 locked version, C2 Stage2, C3 SID gate

**INFRA_MODE = FROZEN.** Issue #774 authorizes one locked full run; it does not authorize
creating or repairing public Infra. `tools/iteration/`, `tools/research/stage2/`,
`tools/research/verification/`, `assets/`, the Stage3 trainer and `CLAUDE.md` are read-only.
Frozen TIGER baselines are not retrained. Issue body sha256
`cd857a57c70f218142e55bf24e9d8b6a5c13b4c1961a03404447858c81bd13bd`.

### C1 — locked version (`results/research/issue774/C1_LOCKED_VERSION.json`, PASS)
- Locked SHA `c61390c0de`; run was produced from its source snapshot digest `7c0d7ee3…`.
- `model/*.py`, `geokernel_ffl.py`, `curvdiff_ffl.py`, `graphcoord.py`, `graphffl.py`,
  `train_rqvae.py`, `graphcoord_reference.py`: git `c61390c0de` = live tree = run snapshot,
  **zero mismatches**.
- Frozen target `e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd`
  (content digest `6ce3feee…`, valid 6,883, asymmetric edges 135,118) verified on disk.
- One declaration-only repair: `target_identity.json` used legacy keys
  `target_path`/`target_sha256`, which `tools/stage4/target_identity.py::declared_target`
  (Stage4 + R2) rejects; renamed to canonical `path`/`sha256` and replaced stale `weights`
  with the kernel's actual `c/Σ|c|`. The trainer reads
  `results/research/issue773/graphffl_geokernel_identity.json`, not this sidecar;
  `git diff c61390c0de` shows this file as the **only** change after the lock.

### C2 — Stage2 (`stage2_metrics.json`, canonical copy under results)
Existing single run `stage2_3e15705f89f74534b43ca5f4e30f0794` (status `completed`, exit 0;
not re-run): 4-rank DDP, per-rank 1024, accumulation 1, global 4096, 1000 epochs, seed 42,
KMeans `random_state=42`, four rank lines in `train_migrated.log`.

| item | value |
|---|---:|
| SID SHA-256 | `d2e901bedcb2443f346ec486a036c5bac3f06b49d963c45219d586732abffbff` |
| L1 / L2 / L3 collision | 0.974400 / 0.267285 / 0.024995 |
| occupancy L1/L2/L3 | 254 / 256 / 256 |
| `l1_hard_er` | 14.42253179897652 |
| L1 positive / negative | 0.073712 / 0.005111 |
| conditional log enrichment | 2.426046 bits |
| kernel min/q25/q50/q75/max | 0.820345 / 0.842545 / 0.949840 / 1.080427 / 1.195005 |
| kernel mean, enhanced/damped | 0.965694, 41.0629% / 58.9370% |
| kernel audit | recomputed from frozen calibration; **max abs drift vs identity = 0.0** |

`conditional_g3` is `MISSING` in the existing evaluator (`legacy defining implementation
removed`), recorded as missing, not filled.

### C3 — SID gate (`C3_SID_QUALITY.json`, PASS)
`allow = true`, `collision = 0.024994960693408563 < 0.40`,
`quant_error = 0.1119` (warning: above the 0.035–0.100 diagnostic band),
`effective_rank = 7.96` (limit 8.0). Per CLAUDE.md §89 only collision is a hard gate;
the vector numbers are recorded with the warning.

Next: Stage3 via `stage3_start` on the SID above.
