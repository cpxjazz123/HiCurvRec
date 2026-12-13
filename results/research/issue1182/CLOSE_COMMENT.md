## #1182 repair closeout

- Removed the `ExportRQVAE.export_sid()` zero-L4 fallback; three-column tokens
  are extended by the shared deterministic `extend_collisions`, and the entry
  is covered by a 5,191/9,922 collision regression.
- Added full host-asset `skipif` to the collision tests.
- Made source digest, git HEAD and run id fail-closed at the trainer and
  Stage-2 child boundary; receipts pin the git SHA.
- Rechecked issue1180/issue1181 receipts; the full log is now `93 passed in
  17.31s` and all paths/hashes match.
- Tests: targeted `17 passed`, receipt `3 passed`, full `93 passed`.
- No training, Stage2 launch, Stage3/4/R2, replay, rerank or postprocess.
