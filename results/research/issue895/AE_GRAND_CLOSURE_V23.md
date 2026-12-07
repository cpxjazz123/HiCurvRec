# AE_GRAND_CLOSURE_V23 — all 34 read-only suites

Repo SHA `b9e049ca945568cbcd29713f5339896edf984d36` · generated 2026-12-07T21:33:49.572274+00:00

## GRAND_CLOSURE_PASS = true

issue894 precheck: 5 passed = true; 34 suites · 140 tests · 140 passed · 0 failed · 0 skipped · 93.21 s.

| issue | suite | tests | passed | failed | skipped | exit |
|---|---|---:|---:|---:|---:|---:|
| `issue855` | `results/research/issue855/test_verify_v23.py` | 3 | 3 | 0 | 0 | 0 |
| `issue857` | `results/research/issue857/test_package.py` | 2 | 2 | 0 | 0 | 0 |
| `issue858` | `results/research/issue858/test_latex.py` | 4 | 4 | 0 | 0 | 0 |
| `issue859` | `results/research/issue859/test_final_package.py` | 3 | 3 | 0 | 0 | 0 |
| `issue860` | `results/research/issue860/test_reproduce_guide.py` | 5 | 5 | 0 | 0 | 0 |
| `issue863` | `results/research/issue863/test_complete_refutations.py` | 4 | 4 | 0 | 0 | 0 |
| `issue864` | `results/research/issue864/test_appendix_bundle.py` | 4 | 4 | 0 | 0 | 0 |
| `issue865` | `results/research/issue865/test_overhead.py` | 3 | 3 | 0 | 0 | 0 |
| `issue867` | `results/research/issue867/test_final_bundle.py` | 4 | 4 | 0 | 0 | 0 |
| `issue868` | `results/research/issue868/test_reference_provenance.py` | 3 | 3 | 0 | 0 | 0 |
| `issue869` | `results/research/issue869/test_baseline_comparison.py` | 4 | 4 | 0 | 0 | 0 |
| `issue870` | `results/research/issue870/test_complete_paper.py` | 4 | 4 | 0 | 0 | 0 |
| `issue872` | `results/research/issue872/test_plot_data.py` | 6 | 6 | 0 | 0 | 0 |
| `issue873` | `results/research/issue873/test_figures.py` | 3 | 3 | 0 | 0 | 0 |
| `issue875` | `results/research/issue875/test_paper_with_figures.py` | 5 | 5 | 0 | 0 | 0 |
| `issue876` | `results/research/issue876/test_artifact_checklist.py` | 4 | 4 | 0 | 0 | 0 |
| `issue877` | `results/research/issue877/test_ae_verify_report.py` | 4 | 4 | 0 | 0 | 0 |
| `issue878` | `results/research/issue878/test_readme_artifact.py` | 4 | 4 | 0 | 0 | 0 |
| `issue879` | `results/research/issue879/test_camera_ready.py` | 3 | 3 | 0 | 0 | 0 |
| `issue880` | `results/research/issue880/test_release_manifest.py` | 4 | 4 | 0 | 0 | 0 |
| `issue881` | `results/research/issue881/test_release_tarball.py` | 4 | 4 | 0 | 0 | 0 |
| `issue882` | `results/research/issue882/test_final_signoff.py` | 6 | 6 | 0 | 0 | 0 |
| `issue883` | `results/research/issue883/test_ae_verify_final.py` | 4 | 4 | 0 | 0 | 0 |
| `issue884` | `results/research/issue884/test_final_release_index.py` | 5 | 5 | 0 | 0 | 0 |
| `issue885` | `results/research/issue885/test_release_tarball_final.py` | 4 | 4 | 0 | 0 | 0 |
| `issue886` | `results/research/issue886/test_final_closure.py` | 4 | 4 | 0 | 0 | 0 |
| `issue887` | `results/research/issue887/test_release_tag_readiness.py` | 4 | 4 | 0 | 0 | 0 |
| `issue888` | `results/research/issue888/test_badge_evaluation.py` | 4 | 4 | 0 | 0 | 0 |
| `issue889` | `results/research/issue889/test_env_repro_spec.py` | 5 | 5 | 0 | 0 | 0 |
| `issue890` | `results/research/issue890/test_ae_suite_catalog.py` | 4 | 4 | 0 | 0 | 0 |
| `issue891` | `results/research/issue891/test_ae_master_runner.py` | 4 | 4 | 0 | 0 | 0 |
| `issue892` | `results/research/issue892/test_idempotency_seal.py` | 5 | 5 | 0 | 0 | 0 |
| `issue893` | `results/research/issue893/test_sanitized_release_export.py` | 6 | 6 | 0 | 0 | 0 |
| `issue894` | `results/research/issue894/test_sanitized_tarball_restore.py` | 5 | 5 | 0 | 0 | 0 |

## Invariants and restoration

- PDF `4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3`;
- 422-file digest `6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543`;
- original archive `84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91`;
- sanitized archive `f5ea7a72a7c47807e51e9650363038169e575a280c6446d7013dc5b5cf159eec`;
- match = true;
- restored pre-existing files: 2; removed newly created build artifacts: 9;
- issue855..894 snapshot: 731 files, changed = [].

The issue875 LaTeX suite regenerated its tracked PDF; the runner restored the pre-run bytes after every suite and re-checked the release digests at the end.
