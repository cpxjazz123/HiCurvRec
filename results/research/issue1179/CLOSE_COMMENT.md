## #1179 repair closeout

- Closed the `ExportRQVAE(model=plain)` bypass: constructor rejects, `_raw()`
  never falls back to plain `get_indices`; real `RQVAE` regression passes.
- Added full host-asset `skipif` coverage to target/export tests.
- Removed six nonexistent `.log` entries from issue1177 receipts; every
  remaining path exists and hashes match.
- Full candidate suite: `85 passed in 112.81s`, exit 0.
- No Stage2/SID/Stage3/Stage4/R2, training, evaluation, rerank or postprocess.
