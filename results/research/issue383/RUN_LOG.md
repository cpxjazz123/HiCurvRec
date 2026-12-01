# Issue #383 — same-forward hard-index activation path

## Defect

The candidate activation used `tokens` from the public forward but the trainer's
intermediate STE rebuilt the encoder output by a second `encoder(batch)` call. With dropout, that
second call can differ from the forward that produced `tokens`; the earlier line also referenced an
unbound `tokens` in a pre-fix revision. The zero-weight entry smoke did not exercise the path.

## Fix

- `RQVAE.forward(..., return_quantized=True, return_encoded=True)` now returns the encoder output
  from the same call as `tokens` and `quantized`.
- `train_rqvae.py` unpacks `tokens, quantized, encoded` from one forward and builds
  `encoded + (q1+q2-encoded).detach()`; the audit path uses the same returned `encoded`.
- Default 4-tuple and 5-tuple forward contracts are unchanged.

## Evidence

- `tests/test_graphcoord2.py`: 6 passed, including a dropout=0.5 test proving a second encoder call
  differs while the same-forward STE equals `q1+q2`.
- four-rank one-epoch micro-run with the auxiliary weight active: `results/research/issue382/ddp_smoke_383.log`
  (`graph=0.004341`, global batch 4096); both heads reload-verified (`HEADS_VERIFY` PASS).
- Formal #382 result remains valid: model dropout is 0, so the same-forward encoder output equals the
  previous second call; the change removes a latent activation-path risk without changing the run.
