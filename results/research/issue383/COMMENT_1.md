Completed. The intermediate head now uses the `encoded` tensor returned by the same forward that produced
`tokens`/`quantized`; no second encoder call remains in the activation path.

- `model/model.py`: `return_encoded=True` returns `(reconstructed, quant_loss, unused, tokens, quantized, encoded)`.
- `train_rqvae.py` line ~461 unpacks that single call; the audit path does the same.
- `tests/test_graphcoord2.py`: 6 passed, including a dropout=0.5 proof that a second encoder call differs while the same-forward STE equals `q1+q2`.
- Four-rank micro-run with active weights (`ddp_smoke_383.log`): graph=0.004341, global batch 4096, both heads reload-verified PASS.
- Formal #382 remains valid because the candidate uses dropout=0; the same-forward tensor is numerically identical to the prior second call, and the change removes the latent NameError/activation-path risk.
