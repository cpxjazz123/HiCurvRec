## #1178 repair closeout

- D1: `train_rqvae.py` now uses `VW.forward_v63`, freezes L1/L2 and feeds only
  `VW.l3_features(out)` to the target head.
- D2: trainer export calls `VX.build_item_sids`, `VX.run_g1_check` and
  `VX.write_manifest`; plain `RQVAE.get_indices` rejection is tested with a real
  model.
- D3: `v63_t63_coords.npz` is committed under the issue1177 target directory;
  identity path is repository-relative; receipts and full-log timing are
  reconciled at `85 passed in 15.01s`.
- D4: host-asset tests now use `skipif`.
- No Stage2/SID/Stage3/Stage4/R2, training, evaluation, rerank or postprocess.
