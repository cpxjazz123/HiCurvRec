# Issue #792 run log — K_geo v11 graphm3 full Stage2/3/4 run

**INFRA_MODE = FROZEN.** Locked implementation `0c2b3655c9`; mechanism, `model/*.py`, frozen
target and protocol unchanged. No tuning, no second seed, no ablation (§19g).

## Lock verification

- `git diff --stat 0c2b3655c9 HEAD -- <m3 v11 tree> <v11 m3 target>` is empty.
- Target `results/research/issue791/graphm3_geokernel_v11_coords.npz` sha256 `dbb89d94…`,
  digest `56e9af76…`; the trainer hash-checks it against the sidecar.
- Infra snapshot start: `infra_snapshot_start.json` (HEAD `0c2b3655c9`).

## Stage2 (MCP, 4-rank DDP)

- Dispatch `stage2_52625d218fc2484693c497faff5e1598`, worker pid `2986904`.
- Admission smoke: `entry` PASS; `behavior_graph` NOT_APPLICABLE.
- Training: exit 0, `world_size=4`, `batch_size_per_rank=1024`, accumulation 1,
  `global_batch_size=4096`, `last_epoch=1000`, `source_digest=e2c62484…`, 49.9 s.
- Graph coordinate loss engaged from `RAMP_START_EPOCH=500`.
- Artifacts: `item_sids.json` sha256 `81ae1435…` (9,922 items × 4 codes), `rqvae_best.pth`,
  `graphcoord_head.*`, `completion_receipt.json`, `export_manifest.json`, `archive_binding.json`
  (`5f13f34b…`).

## C2 metrics (written before Stage3 scores were read)

- L1/L2/L3 collision `0.976214 / 0.434086 / 0.072667`; occupancy `236/256/256`;
  `l3_refinement_gain_bits 1.073552`; `l1_hard_er 16.174541`;
  L1 P/N `0.115897 / 0.007165`, conditional log enrichment `1.790353` bits.
- Kernel audit recomputed from the frozen #572 m3 calibration: `[0.483652, 1.071741]`,
  q25/q50/q75 `0.8395 / 0.9117 / 0.9632`, mean `0.891380`, enhanced `8.10%` / damped `91.90%`,
  max abs drift vs the #791 identity `0.0`.
- Canonical record: `results/stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v11_rq/stage2_metrics/81ae1435….json`
  (sha256 `7e49138f…`).

## C3 admission gate

`sid_quality` → `allow=true`, collision `0.0727 < 0.40`; quant error `0.061` and effective rank
`4.20` inside the diagnostic band, no warnings. `C3_SID_QUALITY.json`.

## Stage3 (MCP, clean 4-card DDP)

- Dispatch pid `3028465`; protocol gate verified `NUM_EPOCHS=150`, `NO_EVAL=True`,
  `SKIP_TEST=False`, `SEED=42`, `BEAM_SIZE=20`, 4×1024 DDP (global 4096).
- Archive binding `5f13f34b…`; layer record reused (sha256 `7e49138f…`).
- Same-run step-by-step trace, not a replay.

## Forbidden operations

No tuning / second seed / ablation; no mechanism or trainer edit; no gate bypass.
