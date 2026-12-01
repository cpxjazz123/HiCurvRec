# Issue #369 INFRA_FAULTS

## Fault

`results/research/issue139/decode_trace.py` cannot reproduce a **four-rank DDP Stage3 generation**.
The canonical producer refuses with `724` rank mismatches on 24,772 rows; the five-piece R2 archive
therefore cannot be produced (CLAUDE.md §6b requires a trace that reproduces every archived
`target_rank` with 0 mismatches).

This is a public-Infra limitation, not a mechanism error. Mode is `FROZEN`; the producer and the Stage3
trainer are read-only.

## Evidence

| Attempt | Command | Result |
|---|---|---|
| Canonical producer | `python3.10 results/research/issue139/decode_trace.py TIGER_2018_hop2diff_rq --generation Amazon_2018_Instruments/Dec-01-2026_12-46-06` | exit 1, `724 mismatches`, no `decode_trace.npz` (`decode_trace.log`) |
| Merged replay, infer batch 1024 | `replay_check.py` | 724 mismatches; archived hit 0.079041 vs replay 0.079848 (`replay_check.log`) |
| Per-rank replay, each rank on its own GPU, infer batch 1024 | `replay_rank.py` | rank0 **0**; rank1 **254**; rank2 **243**; rank3 **227**; total 724 (`replay_rank.log`) |

All previously archived Stage3 runs in this repository (`TIGER_2018_beh_rq`, `gritaux`, `qincoaux`,
`rotaux`, `r3aux`) have `stage3_world_size = 1` and a single `predictions/rank0.jsonl`; the frozen
producer was only exercised on single-rank generations. Our run has `stage3_world_size = 4`,
`infer_size = 1024`, four prediction shards, and the single-process replay does not reproduce ranks
1–3. Rank 0 matches exactly, which rules out a global beam-implementation error.

## Impact

- Stage2, admission, Stage3 training/test and the headline result are complete and valid.
- `upload_stage3.py` cannot be used: it requires `decode_trace.npz` and the trace is refused.
- The issue's "保存逐样本预测和逐步 beam" and CLAUDE.md §6b five-piece archive are blocked.
- No code or data was modified to bypass the refusal; no manual trainer invocation, no R2 upload.

## Existing interfaces tried

- `results/research/issue139/decode_trace.py` (the canonical producer).
- A read-only diagnostic replays the same `traced_search` with infer batch 1024 and per-rank shard
  order on each rank's own GPU. Both reproduce the same mismatch pattern.
- `TEST_ONLY_CKPT` exists in the Stage3 trainer but is a source constant; the MCP `stage3_start` does
  not expose it, and editing the Stage3 entry is forbidden in `FROZEN`.

## Minimal options (owner decision)

- **A (BUILD)**: authorize a fix to the decode-trace producer so it replays DDP rank shards with the
  original rank's inference state, and re-run it for this generation.
- **B**: authorize a single-GPU `TEST_ONLY_CKPT` evaluation of the same checkpoint through the Stage3
  interface so the generation is trace-compatible; report both the DDP4 and single-rank metrics.
- **C**: waive the decode-trace requirement for this DDP4 generation, archive the other four pieces,
  and record the gap in the R2 ledger.

Until an option is authorized, the issue stays OPEN (`INFRA_BLOCKED`) and the Stage3 result remains
reported but unarchived.

## Addendum: concurrent commit during the run

HEAD moved from `6aa504544` to `87987f298` while this issue was running. Two commits landed:

- `eccba045f` "feat(stage3): record the decode trace inside the test (owner request)"
- `87987f298` "fix(stage2): differentiable Sinkhorn-balanced usage KL for the LETTER diversity (issue 357)"

The Stage3 run therefore used trainer sha256 `8232faa...` (the new in-test recorder), not the
`34bc57d...` captured in `INFRA_BASELINE.sha256`. The run's `test_final.json` binds `8232faa...`; the
frozen protocol fields still matched. The mechanism and the headline result are unaffected.

The new in-test recorder also fails for this four-rank generation:

- `record_with_model` replays the **full** test dataset on rank 0 (`GenRecDataLoader(dataset, ...)`)
  and compares against all four prediction shards, so ranks 1–3 can never match in a DDP4 run.
- Its refusal is a `SystemExit`, which is not caught by the trainer's `except Exception`, so rank 0
  exits after writing `test_final.json`; no warning appears in `HG_Rec.log` and no `decode_trace.npz`
  is written.

This is the same single-rank assumption as the standalone producer, not a second independent fault.
