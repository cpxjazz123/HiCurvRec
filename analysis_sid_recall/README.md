# analysis_sid_recall (historical)

The R2-backed analysis entry points (`analysis.py`, `structure_retention.py`, and the
`qknn_*` / `community_retention_correlation.py` scripts) were removed on 2026-12-11
together with the R2 retirement.

The remaining Python here builds the training behaviour graph used by the named-graph
lineage: `build_behavior_graph.py` and `build_directed_behavior_graph.py`. Historical
JSON/Markdown results are retained under `results/`. R2 no longer stores any GenRec data.
