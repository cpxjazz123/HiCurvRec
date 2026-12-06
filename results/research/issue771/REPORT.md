# Issue #771 — SimRQ / SimVQ full Stage2 + Stage3

## Verdict

Completed. The fixed SimRQ build ran one formal Stage2 and one frozen Stage3
evaluation. Stage2 collapsed at the semantic levels and is recorded as such; the
issue-authorized Stage3 waiver was used. The result is archived and the Stage4
audit passes.

## Fixed identity

| Item | Value |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_simrq_rq/` |
| Source commit | `926d13cfe5794bd28e82950be4e1780ef4202831` |
| Config SHA-256 | `216cf4721dfb0bbad3c5cbde63d69e2ec835bac13a8d762678c0d195401c5ee4` |
| Stage2 run | `stage2_2a9cf964c9ec4e8cab4da18d2de34f0a` |
| Stage3 trainer | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` |

## Stage2

| Item | Value |
|---|---|
| Epochs | 1000 |
| Device | single GPU, batch 4096 |
| SID SHA-256 | `f7ad54227c2b9d6a8d0b0b150ded188feed691a7ff5f7e0cdd3601aa0f3a499f` |
| Checkpoint SHA-256 | `7246270d6e0643414934f4be609fdc6d2fc739a4602a710fce8e0202cb8de8b6` |
| Export manifest SHA-256 | `8c11ab7f5772f5c47961c5b72991c61392f8197c68e55326fe74197ea0fd59fb` |
| Archive binding SHA-256 | `b8e28f0a0ca22b667b5c5feb195eb0e95c0d87f125c25121bc5d9bdf4201080b` |

### Collapse (recorded, not repaired)

| Metric | Value |
|---|---:|
| Trainer raw collision | 0.9808506349526305 |
| Stage2 metrics L3 collision | 0.9808506349526305 |
| Distinct L2 prefixes | 1 |
| Distinct trigrams | 190 |
| L1 / L2 / L3 occupancy | 1 / 1 / 190 |
| L1 Hard ER | 1.0 |
| L3 refinement gain | 5.865784432491764 bits |
| Conditional G3 | 0.0 bits |

The three semantic levels collapsed; the 4-level extension gives unique rows but
does not repair the semantic structure. Stage3 was run under the explicit
issue-authorized waiver and is labelled as an out-of-gate measurement.

Metrics record:
`results/stage2_RQ-VAE/TIGER_2018_simrq_rq/stage2_metrics/f7ad54227c2b9d6a8d0b0b150ded188feed691a7ff5f7e0cdd3601aa0f3a499f.json`

### Export/reload note

The live trainer export and checkpoint re-export differed on 44 items
(`original_differing_items=44`); the framework rewrote the canonical SID from
the checkpoint. After rewriting: `differing_items=0`, `same_l1=1.0`,
`same_l3=1.0`, `tokens_match=true`.

## Stage3

| Item | Value |
|---|---|
| Generation | `results/stage3_T5Train/TIGER_2018_simrq_rq/logs/Amazon_2018_Instruments/Dec-06-2026_23-10-52` |
| Protocol | `world_size=1`, batch 4096, infer 512, 150 epochs, seed 42, beam 20 |
| Stage3 checkpoint SHA-256 | `6151e1952a01caa94c5a893026ff796d0b236571c7835578b7c4baf819f52a44` |
| test R@5 | **0.06991764895850153** |
| test R@10 | **0.08041336993379622** |
| test NDCG@5 | 0.06142221779980751 |
| test NDCG@10 | 0.06480405788895284 |
| n_eval | 24772 |
| Decode trace rows / rank mismatches | 24772 / 0 |

The result clears the current `0.065` line.

## Audit and archive

| Item | Value |
|---|---|
| Stage4 audit | `results/research/stage4/audits/audit_20261206T123535Z.json` |
| Mode / verdict | `single-gpu` / **PASS** |
| `archive_ready` | true |
| R2 number | `401` |
| Prefix | `r2:genrec/401/` |
| Six pieces | source, SID, checkpoint, `recall.json`, `decode_trace.npz`, `decode_trace_table.csv` |
| Trace SHA-256 | `fd74e5b33a849c7e092a7d2724f4d238403064848b871ebba83f3b2a205ab29a` |
| Table SHA-256 | `fe6b8eba99ab4c10460151c2845eb3a521e4f3cda82a87fbbeb8940a9eb2bf5c` |
| Recall SHA-256 | `d3ea5a880109ada94ff2f77d0fe3f743769bf06373848bd471da26dad9c75e37` |

Stage3 used the issue-fixed `a078...` trainer snapshot with batch 4096.
