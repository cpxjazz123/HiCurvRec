# Issue #747 — HypRQ-VAE aligned full Stage2 + Stage3

## Verdict

Completed. The fixed build ran one formal Stage2 training and one frozen-protocol Stage3
evaluation; the SID/checkpoint/decode chain is archived and the Stage4 audit passes in
**single-GPU** mode.

## Fixed identity

| Item | Value |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_hyprq_rq` |
| Source commit | `45799a7dc2969cc7e51f70c9ef1b79cad1705427` (implementation `38e66a6cde4b`) |
| Config | `config/train_config.json`, SHA-256 `b0d712f4991be4f9851e6dfdf9ae432a5e5b2b6914dbcff6652dac3dab7628c6` |
| Stage2 run | `stage2_23ad83944b784c11a75762c631ab8017` |

## Stage2

| Item | Value |
|---|---|
| Epochs | 1000 (frozen, no early stop, no tuning) |
| Device | single GPU, `world_size=1` |
| SID | `.../stage2_23ad83944b784c11a75762c631ab8017/TIGER_2018_hyprq_rq/result/item_sids.json` |
| SID SHA-256 | `2bfd4e6a9fcb20e9a51bc944d1355dc3e091b712079acf655d9b319008c65aec` |
| Checkpoint SHA-256 | `0cf431c24c7119488658fd0fd617eba8d68b127a8901d5f9c14cb9a542b67dbd` |
| Export manifest | `80794f0278cbfcfa76571d99660e8327a54c014976919aeb98f3b39e45bd35a6` |
| Archive binding | `3987a14e20c72a53cd44db745edbfcf458d19b276e0df0ee75a277a0fd50eef7` |
| Reload identity | `same_l1=1.0`, `same_l3=1.0`, `differing_items=0`, `tokens_match=true` |

Layered SID record (`results/stage2_RQ-VAE/TIGER_2018_hyprq_rq/stage2_metrics/<sid>.json`):

| Metric | Value |
|---|---|
| L1 Hard ER | 10.195350146064994 |
| Distinct L2 prefixes | 5735 |
| Distinct trigrams | 9179 |
| L3 collision | 0.07488409594839751 |
| L3 refinement gain | 1.0395750258933596 bits |
| Conditional G3 | 2.2702878478399704 bits |
| Code usage (L1/L2/L3) | 218 / 255 / 256 of 256 |

The SID-quality gate measured quantisation error `0.0443` and effective rank `11.12`;
effective rank is a diagnostic warning only (limit 8.0), and collision is far below the
hard `0.4` gate.

## Stage3

| Item | Value |
|---|---|
| Generation | `results/stage3_T5Train/TIGER_2018_hyprq_rq/logs/Amazon_2018_Instruments/Dec-06-2026_18-32-09` |
| Trainer SHA-256 | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` |
| Protocol | `world_size=1`, batch 4096, infer 512, 150 epochs, seed 42, beam 20 |
| Stage3 checkpoint SHA-256 | `6e36e596a068f8184ab3d86b66a285bf7f1b975f08a0c386dcb0beff13ae73e6` |
| test @10 | **0.08202809623768771** |
| test @5 | 0.06709187792669143 |
| NDCG @10 | 0.06235214104723573 |
| Decode trace | `decode_trace.npz`, 24,772 rows, 0 rank mismatches, R@10 reproduced |

`test_recall@10 = 0.0820 > 0.065`, so the arm passes the current Stage3 acceptance line.

## Stage4 audit

Stage4 is the read-only cross-artifact audit over completed Stage3 generations. It checks
the SID/checkpoint/export/binding hashes, per-user predictions, per-rank decode-trace
shards and manifest, merged trace rank/recall reproduction, the metrics stream, the
terminal `Epoch 150/150` log line, and the Stage2 metric target identity.

The audit now distinguishes the two execution modes explicitly:

| Mode | Expected per-rank batch | Trace shards |
|---|---|---|
| single-GPU (`world_size=1`) | 4096 | `rank0.npz` |
| four-rank (`world_size=4`) | 1024 | `rank0..rank3.npz` |

This issue's generation:

| Item | Value |
|---|---|
| Audit report | `results/research/stage4/audits/audit_20261206T081307Z.json` |
| Mode | `single-gpu` |
| Verdict | **PASS** |
| `archive_ready` | true |
| Issues | none |

The mode split was also verified against a four-rank generation
(`TIGER_2018_graphwedge_geokernel_rq`, `Dec-06-2026_17-27-36`: `mode=four-rank`,
`PASS`, `archive_ready=true`; report `audit_20261206T081357Z.json`).

The single-GPU trace receipt materialization (rank shard, manifest, derived checkpoint
hash) is implemented by `results/research/issue747/materialize_stage4.py`; it only
derives receipt fields from the existing test artifacts, never re-decodes or changes a
metric.

## Archive

| Item | Value |
|---|---|
| R2 number | `388` |
| Prefix | `r2:genrec/388/` |
| Contents | mechanism source, `item_sids.json`, `rqvae_best.pth`, `recall.json`, `decode_trace.npz`, `decode_trace_table.csv` |
| Trace SHA-256 | `d6ebd1ab92da1db6fc35b1eeb95ae2c1f205b8c2e91247dbfcc3d72dfe3b8e03` |
| Recall SHA-256 | `e55ead57fae4bd6c1b1b207187ebc3bda755375ee6e007901c7f778d902d5e04` |
| Table SHA-256 | `886e4c3c495a57159f258246756287d47fce417916d33540ab27a4dd8baab283` |

## Reproduction notes

- Stage2 was launched through the MCP single-GPU path (`stage2_start`) and completed with
  exit 0; no source/config changes were made.
- Stage3 was launched from the fixed trainer SHA and the formal SID; no waiver was used
  because collision `0.0749 < 0.4`.
- The SID-quality reader now accepts the HypRQ codebook key
  `rq.vq_layers.<i>.embedding.weight` in addition to the existing `embed.weight` shapes.
- The Stage4 audit mode split is covered by `tools/stage4/tests/test_audit.py`
  (16 tests pass).
