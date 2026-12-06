# Issue #784 run log — K_geo v10 full Stage2/3/4 run (graphwedge)

**INFRA_MODE = FROZEN.** Locked implementation `f94338f89a`; no mechanism, `model/*.py` or
protocol change was made. No tuning, no second seed, no ablation (§19g).

## Lock verification

- `git diff --stat f94338f89a HEAD -- stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq` is
  empty: the run uses exactly the audited tree.
- Frozen target `results/research/issue780/graphwedge_geokernel_v10_coords.npz`
  sha256 `9909529d…`, content digest `4b8c1b35…`; the trainer refuses a hash mismatch.
- Infra snapshot start: `infra_snapshot_start.json` (HEAD `8ad1950ac5`).

## Stage2 (MCP, 4-rank DDP)

- Dispatch `stage2_f19e67d73dc544268e5c8d21bd1ccecc`, worker pid `637228`, launcher pid `646021`,
  port `50751`, `--nproc_per_node=4`.
- Admission smoke: `entry` PASS (one epoch exports levels 254/246/248, collision 0.0901);
  `behavior_graph` NOT_APPLICABLE (tree does not read a behaviour graph).
- Training: exit 0, `world_size=4`, `batch_size_per_rank=1024`, accumulation 1,
  `global_batch_size=4096`, `last_epoch=1000`, `source_digest=0a48587e…`, 47.8 s.
- Graph coordinate loss engaged from the frozen ramp (`RAMP_START_EPOCH=500`, weight → 0.02):
  at epoch 975 `graph_loss=0.00454`, `graph_weight=0.019`, `graph_valid_rows=824.3`, coverage 0.999.
- Artifacts: `item_sids.json` sha256 `488b4ece…` (9,922 items × 4 codes), `rqvae_best.pth`,
  `graphcoord_head.*`, `completion_receipt.json`, `export_manifest.json`, `archive_binding.json`
  (`60b984e1…`).

## C2 metrics (written before Stage3 scores were read)

- L1/L2/L3 collision `0.975408 / 0.348115 / 0.037291`; occupancy `244/256/256`;
  `l3_refinement_gain_bits 0.854117`; `l1_hard_er 18.889044`;
  L1 P/N `0.107944 / 0.005715`, conditional log enrichment `2.899307` bits.
- Kernel audit recomputed from the frozen #572 calibration: `[0.205776, 1.128355]`,
  mean `0.753297`, enhanced `22.08%` / damped `77.92%`, max abs drift vs the #780 identity `0.0`.
- Canonical record: `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq/stage2_metrics/488b4ece….json`
  (sha256 `920ecdc2…`).

## C3 admission gate

`tools/research/stage2/sid_quality.py` → `allow=true`, collision `0.0373 < 0.40`; warnings only
(quant error `0.127 > 0.100`, effective rank `11.42 > 8.0`). `C3_SID_QUALITY.json`.

## Stage3 (MCP, clean 4-card DDP)

- Dispatch pid `697084`, protocol verified by the MCP gate: `NUM_EPOCHS=150`, `NO_EVAL=True`,
  `SKIP_TEST=False`, `SEED=42`, `BEAM_SIZE=20`, 4×1024 DDP (global 4096).
- Archive binding `60b984e1…`; layer record reused (sha256 `920ecdc2…`).
- Generation `Dec-07-2026_10-31-26`; 150/150 epochs; test `2,428 / 24,772` hits,
  `R@10 0.09801388664621347`, `R@5 0.07843533`, `NDCG@10 0.07278164`; `rank_mismatches=0`;
  `stage3_checkpoint_sha256 8631206d…`; `archive_binding_sha256 60b984e1…`.
- Same-run trace artefacts: `decode_trace.npz` (`524ee1af…`), `decode_trace_manifest.json`
  (`0b396d08…`), `decode_trace_table.csv` (`b67b1efb…`), `predictions/` (4 shards).
- Verdict against the frozen gate `2,451`: **FAIL (−23 hits, −0.093 pp)**; +13 vs v9 `#778`,
  −113 vs v5 `#751`.

## Stage4 and archive

- `stage4_audit` (arm filter): `verdict=PASS`, `archive_ready=true`, `issues=[]`,
  report `results/research/stage4/audits/audit_20261206T234204Z.json`.
- R2: `r2:genrec/407/`, 52 files, ledger key `407`, note records the 2,428/2,451 result.

## Independent recomputation

- `tools/iteration/analysis.reduce_predictions` over the four prediction shards reproduces all
  four headline metrics exactly (`REPLAY_REDUCTION.json`, sha256 `9a627d03…`).
- `SID_CHAIN_CHECK.json`: analyzer `sid_chain` equals the §63 record on
  distinct L3 triples `9,552`, distinct L2 `6,468`, collision `0.037291`, refinement `0.854117`.
- `tools/iteration/replay.py::write` output kept under `replay/`: independent-reduction and
  artefact checks PASS; its four `sid_chain` rows show `expected=None` because that writer reads a
  nested `catalogue` block the §63 flat record does not have. The canonical record was not
  rewritten (history immutable, §63).

## Infra integrity (close)

`infra_snapshot_end.json` equals `infra_snapshot_start.json` on all ten protected components;
HEAD unchanged at `8ad1950ac5`.

## Forbidden operations

No tuning / second seed / ablation; no mechanism or trainer edit; no gate bypass.
