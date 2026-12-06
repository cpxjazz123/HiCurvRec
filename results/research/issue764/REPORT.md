# Issue #764 — SDQ-VAE full Stage2 + Stage3

## Verdict

Completed. The fixed SDQ-VAE build ran one formal Stage2 training and one frozen
Stage3 evaluation; the Stage2 SID was above the collision gate, so Stage3 was
run under the documented waiver. The result is archived and the Stage4 audit
passes.

## Fixed identity

| Item | Value |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_sdq_rq/` |
| Source commit | `ce5da5184873c8ec7c27c91837e7d98fc42c2fd5` |
| Config SHA-256 | `83c5e0f42a74aab7dd44174bbec9543f278ab4c646cff4d7cd004ff0c71c6418` |
| Stage2 run | `stage2_1f48798e87bc4c03b6199f6306a96e51` |
| Stage3 trainer | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` |

## Stage2

| Item | Value |
|---|---|
| Epochs | 1000 |
| Device | single GPU, batch 4096 |
| SID | `.../stage2_1f48798e87bc4c03b6199f6306a96e51/TIGER_2018_sdq_rq/result/item_sids.json` |
| SID SHA-256 | `eaf6b70f6b6eb538bf7162120b6b2b38ca790718c6cfd586cfdbd4aff0ecc0fd` |
| Checkpoint SHA-256 | `49dae8b63b61e042c68637103e9e327e4918dc8998603200eb965f5f87276081` |
| Export manifest SHA-256 | `8c32bf6f0f5b6ea39e7f85d7673e77754eef69e24913ce295c6405d80b12acce` |
| Archive binding SHA-256 | `49bc4beb3e45613138589e95b068ad8b80eaa290573475ed94029f4f3042304b` |

### SID quality (waiver)

| Metric | Value |
|---|---:|
| Trainer raw collision | 0.5376940133037694 |
| Stage2 metrics L3 collision | 0.5386010884902237 |
| Distinct L2 prefixes | 100 |
| Distinct trigrams | 4578 |
| L1 / L2 / L3 occupancy | 43 / 8 / 254 |
| L1 Hard ER | 1.6822084038180352 |
| L3 refinement gain | 5.991495306413423 bits |
| Conditional G3 | 0.0 bits |

The collision is above the `0.4` Stage3 gate; Stage3 was run under the explicit
issue-authorized waiver and is labelled as an out-of-gate measurement.

Metrics record:
`results/stage2_RQ-VAE/TIGER_2018_sdq_rq/stage2_metrics/eaf6b70f6b6eb538bf7162120b6b2b38ca790718c6cfd586cfdbd4aff0ecc0fd.json`

### Export/reload note

The live trainer export and a fresh checkpoint load disagreed on 2,581 items
(`original_differing_items=2581`); the framework's export check therefore
rewrote the canonical SID from the checkpoint
(`rewritten_from_checkpoint=true`). The canonical SID then reproduces exactly:
`differing_items=0`, `same_l1=1.0`, `same_l3=1.0`, `tokens_match=true`.
The Stage2 result is bound to the checkpoint and the rewritten canonical SID.

## Stage3

| Item | Value |
|---|---|
| Generation | `results/stage3_T5Train/TIGER_2018_sdq_rq/logs/Amazon_2018_Instruments/Dec-06-2026_22-21-32` |
| Protocol | `world_size=1`, batch 4096, infer 512, 150 epochs, seed 42, beam 20 |
| Stage3 checkpoint SHA-256 | `4455668de3f2a99a9118265f57e8b5f52a7256bd372d0ac70c30c6fd1772943b` |
| test R@5 | **0.06555788793799451** |
| test R@10 | **0.07706281285322138** |
| test NDCG@5 | 0.0581203576776827 |
| test NDCG@10 | 0.06181725698427512 |
| n_eval | 24772 |
| Decode trace rows / rank mismatches | 24772 / 0 |

The result clears the current `0.065` line.

## Audit and archive

| Item | Value |
|---|---|
| Stage4 audit | `results/research/stage4/audits/audit_20261206T114552Z.json` |
| Mode / verdict | `single-gpu` / **PASS** |
| `archive_ready` | true |
| R2 number | `398` |
| Prefix | `r2:genrec/398/` |
| Six pieces | source, SID, checkpoint, `recall.json`, `decode_trace.npz`, `decode_trace_table.csv` |
| Trace SHA-256 | `d7e25532ebff1c1d498c21bf802e084355c613e92b0c65e7dd3731f65bc9254f` |
| Table SHA-256 | `1489a1b4e1af8086d980837b82bd2790abe5e0589461b8fb85066f96c2cc80ae` |
| Recall SHA-256 | `9c2e8f20a5b316cee562179650904004daeb274620fb82c1491b8658d9d5593f` |

The Stage3 run used the issue-fixed `a078...` trainer snapshot with batch 4096.
