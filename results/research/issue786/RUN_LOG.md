# Issue #786 run log — K_geo v11 full Stage2/3/4 run (graphwedge)

**INFRA_MODE = FROZEN.** Locked implementation `3d3c8341b6`; mechanism, `model/*.py`, frozen
target and protocol unchanged. No tuning, no second seed, no ablation (§19g).

## Lock verification

- `git diff --stat 3d3c8341b6 HEAD -- <v11 tree> <v11 target>` is empty.
- Target `results/research/issue785/graphwedge_geokernel_v11_coords.npz`
  sha256 `ecb222c6…`, digest `8573a153…`; the trainer hash-checks it against the sidecar.
- Infra snapshot start: `infra_snapshot_start.json` (HEAD `3d3c8341b6`).

## Stage2 (MCP, 4-rank DDP)

- Dispatch `stage2_95c70f95854047d499edf251395c0ad7`, worker pid `1559388`.
- Admission smoke: `entry` PASS; `behavior_graph` NOT_APPLICABLE (tree does not read a behaviour
  graph).
- Training: exit 0, `world_size=4`, `batch_size_per_rank=1024`, accumulation 1,
  `global_batch_size=4096`, `last_epoch=1000`, `source_digest=92149ac9…`, 52.5 s.
- Graph coordinate loss engaged from `RAMP_START_EPOCH=500` (weight → 0.02).
- Artifacts: `item_sids.json` sha256 `09e79a2d…` (9,922 items × 4 codes), `rqvae_best.pth`,
  `graphcoord_head.*`, `completion_receipt.json`, `export_manifest.json`, `archive_binding.json`
  (`346b53d0…`).

## C2 metrics (written before Stage3 scores were read)

- L1/L2/L3 collision `0.975307 / 0.359303 / 0.038198`; occupancy `245/256/256`;
  `l3_refinement_gain_bits 0.891076`; `l1_hard_er 18.760354`;
  L1 P/N `0.112950 / 0.006021`, conditional log enrichment `1.639116` bits.
- Kernel audit recomputed from the frozen #572 calibration: `[0.160643, 1.167423]`,
  q25/q50/q75 `0.4603 / 0.7466 / 0.8951`, mean `0.671242`, enhanced `5.65%` / damped `94.35%`,
  max abs drift vs the #785 identity `0.0`.
- Canonical record: `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq/stage2_metrics/09e79a2d….json`
  (sha256 `b342569e…`).

## C3 admission gate

`sid_quality` → `allow=true`, collision `0.0382 < 0.40`; quant error `0.128` and effective rank
`11.65` outside the diagnostic band (warnings only, §89). `C3_SID_QUALITY.json`.

## Stage3 (MCP, clean 4-card DDP)

- Dispatch pid `1614616`; protocol gate verified `NUM_EPOCHS=150`, `NO_EVAL=True`,
  `SKIP_TEST=False`, `SEED=42`, `BEAM_SIZE=20`, 4×1024 DDP (global 4096).
- Archive binding `346b53d0…`; layer record reused (sha256 `b342569e…`).
- Same-run step-by-step trace, not a replay.

## Forbidden operations

No tuning / second seed / ablation; no mechanism or trainer edit; no gate bypass.
