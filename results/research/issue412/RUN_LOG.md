# Issue #412 - selected q2 code gradient path

- Candidate `TIGER_2018_graphrole6_rq` copied from local GraphCoord baseline.
- Role target `results/research/issue386/role_targets.npz` (77d4e78f/f649f18f), 5 columns,
  per-degree-bucket standardisation; role weight constant 0.005 from epoch 1.
- Coordinate supervision restored to `GRAPH_WEIGHT_MAX=0.02`, original 500→1000 ramp.
- q2 path:
  `q2_aux = hard_q2 + (selected_codebook[indices] - selected_codebook[indices].detach())
             + (encoded - encoded.detach())`.
  Forward equals the selected hard q2; backward reaches the selected second-level rows and encoder
  only. The softmax-all-codebook path is removed.
- Per-element mask from `bucket_sd[bucket[item_id], col] > 0 & valid[item_id]`.
- Tests: q2 forward equality, encoder + selected second-code gradient, first/third codebooks none,
  zero-variance/empty mask gradients; 8 tests pass. Four-rank one-epoch smoke passes.
- No Stage2/Stage3 analysis experiment is claimed; historical R2 183 remains.
