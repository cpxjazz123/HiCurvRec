Completed #736.

- Fixed `train_rqvae.py` single-card chunk weighting with `chunk_loss_share(loss, chunk_items, epoch_items)`, replacing `loss / len(loader)`; epoch loss/recon aggregation now sums item-weighted shares.
- Numeric check vs one-batch full reference:
  - 2+1: loss error **5.96e-8**, all-parameter grad error **2.98e-8** (old rule: 7.17e-2 / 1.23e-1)
  - 1+2: loss error **0.0**, grad error **1.49e-8** (old: 1.55e-1 / 2.36e-1)
- Full rot2 suite **23 passed**; real one-epoch entry `check_entry` **PASS**, collision `0.036686`; `audit_ten.py` **10/10 ALIGNED**.
- Candidate commit `7e92c727cb39`; config `1a236440215c`; evidence `results/research/issue354/mechanism_evidence/TIGER_2018_rot2_rq/alignment/7e92c727cb39__1a236440215c__issue736.json`.
- No full Stage2/Stage3, no tuning.

Note: the chunk algebra equivalence uses a fixed hard-assignment RQVAE (SK disabled); production SK Sinkhorn is batch-coupled and cannot be split exactly without changing assignment. The trainer fix is on the item-share weighting rule, not assignment semantics.
