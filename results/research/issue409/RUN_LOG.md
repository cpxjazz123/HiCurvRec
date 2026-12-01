# Issue #409 - q2 role gradient path and zero-variance mask

- `RQVAE.forward(..., return_q2_aux=True)` returns `q2_aux = hard_q2 + (encoded - encoded.detach())
  + (soft_q2 - soft_q2.detach())`, where `soft_q2 = softmax(-dist(residual2, codebook2)) @ codebook2`.
  Forward equals the second-level hard code; backward reaches the encoder (STE term) and only the
  second-level codebook (soft term).
- Role loss is no longer ramped: `role_weight = ROLE_WEIGHT_MAX` (0.005) from the start; coordinate
  weight remains `GRAPH_WEIGHT_MAX=0.02` with the 500→1000 ramp.
- Role columns use `bucket_sd > 0`; zero-variance columns are removed from both prediction and target.
- Tests: `test_role_loss_reaches_encoder_and_only_second_codebook` and
  `test_zero_variance_columns_do_not_contribute_loss` pass; full 4-rank smoke loss finite.
- Source: model/layers.py, model/model.py, train_rqvae.py, tests/test_role5_gradient.py.
- No retrain: issue explicitly requests implementation repair only; R2 182/183 are historical.
