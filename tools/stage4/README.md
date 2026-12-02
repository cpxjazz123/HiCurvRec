# Stage 4 audit MCP

Read-only audit over **every** Stage3 generation. It never trains, never edits a
run, and never deletes evidence.

```bash
python3 tools/stage4/server.py
```

Tool:

- `stage4_audit(arm?, generation?, include_passing?)`
  - walks all `results/stage3_T5Train/**` generations, including old flat
    `test_final.json` runs and runs that only have a trace manifest
  - checks SID / Stage2 checkpoint / export manifest / archive binding hashes
  - checks the frozen Stage3 protocol fields (`150` epochs, seed `42`, beam `20`,
    batch `1024`)
  - checks every prediction row against the SID mapping and the checkpoint sha
  - checks per-rank trace shards, manifest hashes, rank identity receipts, row
    coverage and the merged `decode_trace.npz` identity, recall and rank
    reproduction
  - checks the metrics stream and the actual `Epoch 150/150` log line
  - writes `results/research/stage4/audits/audit_<UTC>.json` and `latest.json`

Verdicts:

| verdict | meaning |
|---|---|
| `PASS` | every core artifact is present and consistent |
| `INCOMPLETE` | an expected artifact is absent (for example merged `decode_trace.npz`) |
| `FAIL` | artifacts are present but disagree (SID hash, prediction target, trace recall, ...) |

`archive_ready` means the core artifact/trace chain passed.  `WARN` items such as
the Stage3 metrics writer's missing final `train_end`/`test` event are reported
but do not block; future runs now record those events before the trace merge.

Run the tests with:

```bash
python3 -m pytest tools/stage4/tests -q
```
