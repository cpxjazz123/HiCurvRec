# Issue #795 run log — K_geo v12 graphm3 full Stage2/3/4 run

**INFRA_MODE = FROZEN.** Locked implementation `5a0b67b0a4`; mechanism, `model/*.py`, frozen
target and protocol unchanged. No tuning, no second seed, no ablation (§19g).

## Lock verification

- `git diff --stat 5a0b67b0a4 HEAD -- <v12 tree> <v12 target>` is empty.
- Target `results/research/issue794/graphm3_geokernel_v12_coords.npz` sha256 `7a56959f…`,
  digest `a0955d49…`; the trainer hash-checks it against the sidecar.
- Infra snapshot start: `infra_snapshot_start.json` (HEAD `8d927a961` — the #794 tree is untouched
  since `5a0b67b0a4`; the only later commit is the correction note).

## Stage2 (MCP, 4-rank DDP)

- Dispatch `stage2_9a3b869693574d2e9e118c1f031b1439`, worker pid `4000867`.
- Admission smoke: `entry` PASS; `behavior_graph` NOT_APPLICABLE.
- Training: exit 0, `world_size=4`, `batch_size_per_rank=1024`, accumulation 1,
  `global_batch_size=4096`, `last_epoch=1000`, `source_digest=acc903c4…`, 49.6 s.
- Graph coordinate loss engaged from `RAMP_START_EPOCH=500`.
- Artifacts: `item_sids.json` sha256 `112c2a09…` (9,922 items × 4 codes), `rqvae_best.pth`,
  `graphcoord_head.*`, `completion_receipt.json`, `export_manifest.json`, `archive_binding.json`
  (`c8a57b84…`).

## C2 metrics (written before Stage3 scores were read)

- L1/L2/L3 collision `0.976315 / 0.445575 / 0.072768`; occupancy `235/256/256`;
  `l3_refinement_gain_bits 1.090492`; `l1_hard_er 12.926623`;
  L1 P/N `0.099225 / 0.007676`, conditional log enrichment `2.358628` bits.
- Kernel audit recomputed from the frozen #572 m3 calibration: unchanged from the #794 identity
  `[0.855169, 1.123861]`, q25/q50/q75 `0.9078/0.9854/1.0757`, mean `0.990809`, enhanced
  `47.61%` / damped `52.39%`, `negative_mass 0`, `asymmetry 0`, max abs drift `0.0`.
- Canonical record: `results/stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v12_rq/stage2_metrics/112c2a09….json`
  (sha256 `41f7d508…`).

## C3 admission gate

`sid_quality` → `allow=true`, collision `0.0728 < 0.40`; quant error `0.061` and effective rank
`4.11` inside the diagnostic band, no warnings. `C3_SID_QUALITY.json`.

## Stage3 (MCP, clean 4-card DDP)

- Dispatch pid `4042928`; protocol gate verified `NUM_EPOCHS=150`, `NO_EVAL=True`,
  `SKIP_TEST=False`, `SEED=42`, `BEAM_SIZE=20`, 4×1024 DDP (global 4096).
- Archive binding `c8a57b84…`; layer record reused (sha256 `41f7d508…`).
- Same-run step-by-step trace, not a replay.

## Forbidden operations

No tuning / second seed / ablation; no mechanism or trainer edit; no gate bypass.
