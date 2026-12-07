# Issue #788 run log — K_geo v11 graphm4 full Stage2/3/4 run

**INFRA_MODE = FROZEN.** Locked implementation `db35fd1b89`; mechanism, `model/*.py`, frozen
target and protocol unchanged. No tuning, no second seed, no ablation (§19g).

## Lock verification

- `git diff --stat db35fd1b89 HEAD -- <m4 v11 tree> <v11 m4 target>` is empty.
- Target `results/research/issue787/graphm4_geokernel_v11_coords.npz` sha256 `c56094b4…`,
  digest `fceb7296…`; the trainer hash-checks it against the sidecar.
- Infra snapshot start: `infra_snapshot_start.json` (HEAD `db35fd1b89`).

## Stage2 (MCP, 4-rank DDP)

- Dispatch `stage2_252a87b8df114ef6b9656f274c87b49c`, worker pid `2335224`.
- Admission smoke: `entry` PASS; `behavior_graph` NOT_APPLICABLE.
- Training: exit 0, `world_size=4`, `batch_size_per_rank=1024`, accumulation 1,
  `global_batch_size=4096`, `last_epoch=1000`, `source_digest=3b8010cd…`, 52.8 s.
- Graph coordinate loss engaged from `RAMP_START_EPOCH=500`.
- Artifacts: `item_sids.json` sha256 `eb334168…` (9,922 items × 4 codes), `rqvae_best.pth`,
  `graphcoord_head.*`, `completion_receipt.json`, `export_manifest.json`, `archive_binding.json`
  (`89650e39…`).

## C2 metrics (written before Stage3 scores were read)

- L1/L2/L3 collision `0.974904 / 0.346100 / 0.035376`; occupancy `249/256/256`;
  `l3_refinement_gain_bits 0.843271`; `l1_hard_er 11.811661`;
  L1 P/N `0.073753 / 0.006244`, conditional log enrichment `2.034301` bits.
- Kernel audit recomputed from the frozen #553 calibration: `[0.768711, 1.052848]`,
  q25/q50/q75 `0.9164 / 0.9380 / 0.9723`, mean `0.946326`, enhanced `13.16%` / damped `86.84%`,
  max abs drift vs the #787 identity `0.0`.
- Canonical record: `results/stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v11_rq/stage2_metrics/eb334168….json`
  (sha256 `2be2e290…`).

## C3 admission gate

`sid_quality` → `allow=true`, collision `0.0354 < 0.40`; quant error `0.086` and effective rank
`7.92` inside the diagnostic band, no warnings. `C3_SID_QUALITY.json`.

## Stage3 (MCP, clean 4-card DDP)

- Dispatch pid `2385323`; protocol gate verified `NUM_EPOCHS=150`, `NO_EVAL=True`,
  `SKIP_TEST=False`, `SEED=42`, `BEAM_SIZE=20`, 4×1024 DDP (global 4096).
- Archive binding `89650e39…`; layer record reused (sha256 `2be2e290…`).
- Same-run step-by-step trace, not a replay.

## Forbidden operations

No tuning / second seed / ablation; no mechanism or trainer edit; no gate bypass.
