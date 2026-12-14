# Issue #1190 checks

| requirement | evidence |
|---|---|
| #1188 full logs identical | `issue1188/pytest_full.txt` = `pytest_v64_full.txt`, 80/62.55 |
| C5 all edges F=0 | `test_c5_all_edges_have_zero_forman_curvature` |
| 8 known graphs | `test_eight_known_graph_forman_truth_table` |
| F=0 end-to-end | `test_f0_asymmetric_triangle_through_full_build_target` |
| full v64 suite | `80 passed in 62.55s` |
| focused Forman tests | `16 passed in 4.90s` |
| training/eval forbidden | not run |
