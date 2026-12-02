# Issue #479 verdict

## Status

**COMPLETED — negative scientific result, full Stage2 -> Stage3 -> Stage4 chain.**

The candidate is `TIGER_2018_graphhub_rq`: the baseline GraphCoord arm with only the L2
codebook initialization replaced by a parent-group aggregate normalized cut. The formal
Stage3 `test_R@10` is `0.10132407556919103`, below the issue threshold
`0.1035846923946391` and below R2 163 (`TIGER_2018_graphcoord_rq`,
`0.10293880187308252`). The result does not support the recall-gain hypothesis.

## Acceptance table

| # | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | copy the GraphCoord baseline and implement parent-group L2 split | 36 tests pass; no-cross-edge fallback; 256 centers; 0 duplicate pairs | `stage2_RQ-VAE/TIGER_2018_graphhub_rq/`, `results/research/issue479/PROVENANCE.json`, `init_evidence.json` | PASS |
| 2 | four-rank Stage2, 1024/rank, global 4096, 1000 epochs, seed 42 | 4 ranks; logs show all; 1000 epochs; wall 47.421 s | `results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/logs/train_migrated.log`, `training_metrics.jsonl` | PASS |
| 3 | SID collision/occupancy and Stage3 gate | collision `0.035375932271719424`; occupancy 251/256/256; gate `allow=true` | `item_sids.json`, `sid_quality.json`, `export_manifest.json` | PASS |
| 4 | Stage3 150 epochs, seed 42, beam 20, same-run beam trace | 150/150; world 4; R@5 `0.08198772808009043`; R@10 `0.10132407556919103`; trace 24,772 rows | `results/stage3_T5Train/TIGER_2018_graphhub_rq/logs/Amazon_2018_Instruments/Dec-02-2026_16-44-55/` | PASS (protocol), negative metric |
| 5 | Stage4 audit | `PASS`, `archive_ready=true`, no issues | `results/research/issue479/stage4_audit.json`; Stage4 audit `audit_20261202T055557Z.json` | PASS |
| 6 | report paired and layered diagnostics | paired hit difference `-40` (`-0.16147` percentage points); full decomposition in `stage3_analysis.json` | `results/research/issue479/stage3_analysis.json` | PASS |

## Paired result

Candidate hits `2510`; reference hits `2550`; candidate-only `429`; reference-only `469`;
both `2081`; neither `21793`. Candidate minus R2 163 is `-0.0016147263038914922` Recall@10;
candidate minus the issue threshold is `-0.002260616825448078`.

First-failure shares (candidate): L1 `0.49843`, L2 `0.33057`, L3 `0.04150`, full SID
`0.00662`. Conditional survival: L2|L1 `0.34093`, L3|L2 `0.75732`, full|L3 `0.94888`.
SID layer metrics: P `0.10556273211690619`, N `0.006335707880896964`, ER
`16.661552915845824`; L3 collision `0.035375932271719424`.

## Root-cause statement

The parent-group split did change the L2 initialization (28 eligible codes; 24 Fiedler
splits and 4 structureless fallbacks in the formal run) and the Stage4 identity chain is
complete. The measured effect is a small decrease in Recall@10, so the evidence refutes the
specific claim that this change would improve GraphCoord on the frozen 2018 protocol. It does
not establish that parent-group structure is irrelevant; that remains an untested hypothesis
outside this single run.

## Infrastructure record

Two existing public-path defects were encountered while running the top-level 2018 arm:
`tools/research/stage2/sid_quality.py` did not find the candidate tree's `EMBEDDING_FILE` for a
top-level result, and `tools/stage4/audit.py` derived `stage2_RQ-VAE/stage2_RQ-VAE` for a
top-level SID. Both are recorded in `DIAGNOSIS.md`; the fixes are limited to path resolution
and are listed in `INFRA.md`. No asset, admission rule or training protocol was changed.

## Closing checks

1. Production code implemented: yes.
2. Required tests/training executed: yes, with logs and exit codes.
3. Frozen protocol respected: yes (four ranks, 1000 epochs Stage2; 150 epochs Stage3; seed 42;
   beam 20; no early stop; no retuning).
4. Infra boundary: disclosed above; no public asset or admission threshold changed.
5. Unfinished work: none in this issue. The negative result is retained for the scheduled
   next-mechanism decision.
