# Issue #752 — GHRQ-VAE full Stage2 + Stage3

## Verdict

Completed, with a **Stage2 SID collapse** recorded as required by issue #752. No
code or configuration was changed after the fixed build; no rerun was attempted.

## Fixed identity

| Item | Value |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_geohrq_rq/` |
| Source commit | `11e940de632cc5460ab1a713066d01724a293c18` |
| Config SHA-256 | `e1bc5d9f45d3a94d24332c46cc76629cd5b1bfce339f92ceb695b6efe8da9fce` |
| Stage2 run | `stage2_4ae5c8c537cf4395b7806d76ef6e5c49` |
| Stage2 source digest | `983ecd4718bf731a7ac4dfd9488fd8e1cc878711562997001e1abd8f9cf569d0` |
| Stage3 trainer | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` |

## Stage2

| Item | Value |
|---|---|
| Epochs | 1000 |
| Actual execution | single GPU, `BATCH_SIZE_PER_RANK=4096` |
| SID | `.../stage2_4ae5c8c537cf4395b7806d76ef6e5c49/TIGER_2018_geohrq_rq/result/item_sids.json` |
| SID SHA-256 | `71c40bbc23e9db3a2c42b6dcac2b29cf5c6fc0af49c61d84beb4ae154a996932` |
| Checkpoint SHA-256 | `79ad63d69cfe4966283274f863842ab68c3a5da65c4fa33725f8909f98deb306` |
| Export manifest SHA-256 | `2463b07b00051da7853c8690dbf756c072e918a6602591c1b1dd3219f97a97bc` |
| Archive binding SHA-256 | `ed4c4e4d45a58a7c1263a91277e5d789e24d4301b91f5e9914543273db025396` |
| Reload identity | `differing_items=0`, `same_l1=1.0`, `same_l3=1.0`, `tokens_match=true` |

### Collapse (recorded, not repaired)

| Metric | Value |
|---|---|
| L3 collision | **0.999596855472687** |
| Distinct L2 prefixes | 4 |
| Distinct trigrams | 4 |
| L1 occupancy | 4 / 256 (`max_usage=7372`) |
| L2 occupancy | 1 / 256 |
| L3 occupancy | 1 / 256 |
| L1 Hard ER | 1.0123064651880052 |
| L1 positive / negative prefix hit | 0.5999515582108833 / 0.5926580327623024 |
| L3 refinement gain | 0.0 bits |
| Conditional G3 | 0.0 bits |

The 4-level SID extension makes all 9,922 exported item rows unique, but the
three semantic levels collapsed. The Stage3 gate therefore reported
`collision=0.9996` and the issue-authorized **waiver** was used; the Stage3 run
is labelled as an out-of-gate measurement, not a passing SID.

Metrics record:
`results/stage2_RQ-VAE/TIGER_2018_geohrq_rq/stage2_metrics/71c40bbc23e9db3a2c42b6dcac2b29cf5c6fc0af49c61d84beb4ae154a996932.json`

## Stage3

| Item | Value |
|---|---|
| Generation | `results/stage3_T5Train/TIGER_2018_geohrq_rq/logs/Amazon_2018_Instruments/Dec-06-2026_20-20-30` |
| Protocol | `world_size=1`, batch 4096, infer 512, 150 epochs, seed 42, beam 20 |
| Trainer SHA-256 | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` |
| Stage3 checkpoint SHA-256 | `3ada0cc31d42c604fb81cf3ff2aae0e7b5b73da3dbd4366c23f2a7f0301aa8b0` |
| test R@5 | **0.04085257548845471** |
| test R@10 | **0.05191345067011142** |
| test NDCG@5 | 0.03409576242499011 |
| test NDCG@10 | 0.037750030843513256 |
| n_eval | 24772 |
| Decode trace | 24,772 rows, rank mismatches 0 |

The result is recorded as the actual outcome; it is below the `0.065` acceptance
line and is not a passing mechanism claim.

## Audit and archive

| Item | Value |
|---|---|
| Stage4 audit | `results/research/stage4/audits/audit_20261206T094512Z.json` |
| Mode / verdict | `single-gpu` / **PASS** (the audit checks artifact consistency, not the research acceptance line) |
| `archive_ready` | true |
| R2 number | `393` |
| Prefix | `r2:genrec/393/` |
| Six pieces | source, `item_sids.json`, `rqvae_best.pth`, `recall.json`, `decode_trace.npz`, `decode_trace_table.csv` |
| Trace SHA-256 | `4bdcea0bb07bebfc866f88cabba02846df6a4f5c72389eab25f0038d9a8e0bcd` |
| Recall SHA-256 | `84d5d25e04ff62ecc7f2a3be057842b043d959f387ce29a55f617b22ccf25b8` |
| Table SHA-256 | `31f011c6ee907ba69ae9ce6bcb5cbe85367eb36952feeee11fd0846366d7ac88` |

The earlier 1024-batch run was not used: issue #752 fixes the Stage3 trainer to
`a078...`, whose `BATCH_SIZE` is 4096. The 4096 run was executed from that exact
trainer snapshot from that exact `a078` snapshot, with the same SID and frozen
protocol.
