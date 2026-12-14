## #1199 completed — corrected split and receipt alignment

- #1196 now builds its graph only from rows before each user's last two rows;
  support uses the penultimate row and offline recovery uses the disjoint final
  row.  Evaluation edges present in the construction graph are removed.
- Zero-support edges are filtered before ranking; `k=5` is the actual positive
  support count, not a padded quota.  Groups 2/3 have equal edge counts and
  uniform weights.
- #1197's module-level `skipif` was moved to the host-only product test; the
  trainer label is `whole_graph_diffusion_coordinate`; its receipt now
  verifies.
- Evidence: `results/research/issue1199/`,
  `results/research/issue1196/`, `results/research/issue1197/`.
- No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay.
