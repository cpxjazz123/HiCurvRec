# Issue #1199 report: corrected #1196 split and #1197 receipt

- #1196 construction graph is built only from `train.parquet` rows before each
  user's last two rows; support is the penultimate row and evaluation is the
  final row.
- Evaluation edges present in the construction graph are removed:
  `evaluation_raw_pairs=21,671`, `evaluation_pairs=20,189`.
- Positive-support filtered edges only: `k=5`; group 1 `68,920` edges; groups
  2/3 `68,925` each; uniform weight `1.0`.
- Offline recovery: `17,887 / 17,900 / 17,887` pairs; R@10
  `0.0086655 / 0.0088268 / 0.0086655`.
- #1197 module-level `skipif` moved to the host-only product test; synthetic
  tests run without host assets; label corrected to
  `whole_graph_diffusion_coordinate`.
- No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay.
- 48 passed in 7.22s (canonical run); no-host: 45 passed, 3 skipped in 7.42s.
