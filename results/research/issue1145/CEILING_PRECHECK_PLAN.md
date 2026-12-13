# Issue #1145 - zero-training ceiling precheck plan

## Preconditions

- `AUTHORIZATION.json` must be `GRANTED` by the owner.
- Frozen checkpoint SHA `e9d01a7f...`; frozen SID SHA `221404d6...`; graph SHA
  `775f99b7...`; 24,772 queries; beam 20.
- No target/SID mutation, no training, no replay.

## Candidate export

Run one inference-only candidate export with the frozen Phase 1 checkpoint and
SID. The generation path must be the same beam-20 path used by Phase 1; set a
candidate-dump flag, disable optimizer/epochs and disable decode-trace shard
writing. **Do not set `GENREC_COUNT_ONLY=1` for this dump**: COUNT_ONLY
suppresses per-query candidate rows, so headroom cannot be computed from it.
The generation step count remains the frozen beam-20 count.

Dump format: one JSON object per query, 24,772 lines:

```json
{"global_row": 0, "target_item": 18,
 "topk": [{"item": 82}, {"item": 1319}, "... 20 entries ..."]}
```

Double-pin:

- `sid_sha256`
- `stage3_checkpoint_sha256`
- `candidate_dump_sha256`

## Compute

```bash
python3.10 results/research/issue1145/ceiling_precheck.py \
  --candidate-dump results/research/issue1145/candidate_dump.jsonl \
  --authorization results/research/issue1145/AUTHORIZATION.json
```

Without `GRANTED`, the script exits with `AWAITING_AUTHORIZATION` and runs no
inference.

Output `CEILING.json`:

- `n_eval`, `hits@10`, `hits@20`, `recall@10`, `recall@20`;
- `headroom` and `headroom/(2,136)`;
- the three pins;
- `gate = {headroom_ge_300, hits20_gt_2136}`;
- `authorized_for_rerank` and conclusion.

## Branch

- `headroom >= 300` and `hits@20 > 2,136` -> `CEILING_PASS`; open a new issue
  for the rank-based rerank comparison.
- Otherwise -> `CEILING_FAILED_CLOSE_CURVATURE`; archive and move to graph
  construction/new representation. No rerun or threshold scan.

## Existing dump note

A Phase 1 prediction dump exists at
`results/stage3_T5Train/TIGER_2018_graphrecip_k64_base_rq/logs/Amazon_2018_Instruments/Dec-10-2026_05-53-27/predictions/rank0.jsonl`.
It is **not silently adopted** here: the contract requires an explicit
`candidate_dump_sha256` and its own pins. If the owner designates this dump, its
SHA and checkpoint/SID pins must be recorded and the contract status updated
before `ceiling_precheck.py` is allowed to consume it.
