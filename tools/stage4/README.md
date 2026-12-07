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
    batch `1024` per rank for four ranks; a single rank may use `1024` on a 40GB
    card or `4096` on an 80GB card, both with no accumulation)
  - checks every prediction row against the SID mapping and the checkpoint sha
  - checks per-rank trace shards, manifest hashes, rank identity receipts, row
    coverage and the merged `decode_trace.npz` identity, recall and rank
    reproduction
  - checks the metrics stream and the actual `Epoch 150/150` log line
  - checks the Stage2 metrics `graph_target` against the candidate source's
    declared target identity (missing declaration is `FAIL`)
  - writes `results/research/stage4/audits/audit_<UTC>.json` and `latest.json`

Verdicts:

| verdict | meaning |
|---|---|
| `PASS` | every core artifact is present and consistent |
| `INCOMPLETE` | an expected artifact is absent (for example merged `decode_trace.npz`) |
| `FAIL` | artifacts are present but disagree (SID hash, prediction target, trace recall, ...) |

`archive_ready` requires `verdict == PASS`, no issue of any status, and a merged
trace.  A missing final `train_end`/`test` event is a blocking WARN: it does not
change the verdict, but it prevents `archive_ready`.  A missing
`decode_trace_manifest.json` is `FAIL`.  There is no log-text fallback for
completion; the metrics stream and `test_final.json` must carry the identity.

Run the tests with:

```bash
python3 -m pytest tools/stage4/tests -q
```
