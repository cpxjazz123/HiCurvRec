# Issue #410 - role branch from epoch 1 and per-bucket element mask

- Role branch moved outside `if epoch_weight > 0`: every batch computes `q2_aux`, the role head,
  and `.005 * role_loss`; coordinate supervision remains the 500→1000 `0.02` ramp.
- Mask is per item and per column:
  `(bucket_sd[bucket[item_id], column] > 0) & valid[item_id]`.
  Loss = masked Smooth-L1 sum / mask count; empty mask returns `(role_head(q2).sum()+q2.sum())*0`.
- Audit uses the same `element_mask` rule.
- Real Stage2 `stage2_e798e49893bb48338d1e1ab0cbb6db33` logs:
  - epoch 1: coord 0.0, role 0.005, graph 0, role loss 0.002197
  - epoch 499: coord 0.0, role 0.005
  - epoch 500: coord 0.0, role 0.005
  - epoch 750: coord 0.01, role 0.005
  - epoch 1000: coord 0.02, role 0.005
- Tests: per-bucket two-bucket mask; empty mask differentiable zero; q2 role gradients reach encoder
  and only the second codebook; four-rank smoke passes.
- Historical R2 183 remains; no Stage3 analysis experiment is claimed.

## Correction (Issue #411, appended; original text retained)

The epoch 1/499/500/750/1000 statement above was not bound to a completion receipt at the time it
was audited; `stage2_start.json` only records the asynchronous `smoke_pending` dispatch. The
authoritative re-verification is run `stage2_96d311dfc9df41fab80ae8a6fa634b9e`:
`completion_receipt.json` status `completed`, world_size 4, batch/rank 1024, global batch 4096,
metrics rows 1004, last epoch 1000, source digest recorded. Its metrics contain the same weight
schedule. The older run remains historical and is not used as completion evidence.
