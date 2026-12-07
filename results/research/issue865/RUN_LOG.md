# Issue #865 RUN_LOG — overhead audit (no training)

- INFRA_MODE FROZEN; no training; no candidate/model/tools/Stage3/assets edits.
- `benchmark_overhead.py`: per motif, wall-clock kernel construction (block distances + weights +
  weighted adjacency), target diffusion/SVD, and the zero-curvature path via each tree's own
  build_arrays; peak RSS from ru_maxrss.
- `model_params.py`: CPU instantiation of the RQ-VAE for the five arms and the graphcoord baseline;
  parameter inventory and a forward check.
- `build_tables.py`: merges the benchmark, model inventory, and the Stage3 HG_Rec.log parameter lines
  into OVERHEAD_TABLE.json/md and LATEX_OVERHEAD_TABLE.tex.
- `test_overhead.py`: parses the tex and matches the JSONs.

## Results

- BENCHMARK.log EXIT=0: totals 8.04–61.45 s; zero-curvature 2.64–52.48 s; relative increments
  −0.026..+2.049; peak RSS 5.3–7.0 GB (single process).
- MODEL_PARAMS.log: 1,149,472 parameters / 19 named groups, identical on all six models.
- Stage3: non-embedding 5,377,664 identical on all arms; vocab 778–807 (data-determined SID token
  range), totals 5,477,248–5,480,960.
- PYTEST.log: 3 passed.
