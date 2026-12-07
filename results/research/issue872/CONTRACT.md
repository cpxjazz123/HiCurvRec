# Issue #872 CONTRACT — plot data package + executive summary (no training)

- issue: #872 (【图结构监督迭代】论文绘图数据与执行摘要归档, 禁训)
- body sha256: see RUN_LOG.md
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue872/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/`, or `issue855..870`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | `PLOT_DATA_V23.json` has Series A-D | 4 series, all five motifs | issue857 MAIN_TABLES, issue865 OVERHEAD_TABLE, issue868 REFERENCE_PROVENANCE, issue869 BASELINE_COMPARISON | builder writes only `results/research/issue872/` |
| C1a | Series A: v23 vs frozen Euclidean baseline vs Stage-1 vs base_rq | hits@10 for all four groups; R@10/NDCG@10 where the source records them | issue857 `stage3`/`baseline`/`stage1`; issue868 `base_rq` | source JSON paths recorded per cell |
| C1b | Series B: conditional L2\|L1 vs L3\|L2 and first-loss L1/L2/L3/full | all five motifs | issue857 `stage3` | exact source values |
| C1c | Series C: kernel+SVD construction time vs hits@10 gain | five scatter points | issue865 `benchmark`; issue857 `baseline.delta_hits` | exact source values |
| C1d | Series D: v23 mean/best vs base_rq vs 21 external arms | 5 v23 rows, 21 external rows, sorted | issue869 comparison | exact source values |
| C2 | `EXECUTIVE_SUMMARY_V23.md` | one page, CN+EN, no number absent from PLOT_DATA | PLOT_DATA | summary numbers re-derived from the JSON |
| C3 | `test_plot_data.py` | every number 100% matches the four source JSONs | the four sources | `pytest` with `genrec_env_v2` python3.9 |

## Scope of changes

Only `results/research/issue872/**`. No computed evidence is regenerated; the sources are read-only.
