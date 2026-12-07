# Issue #872 REPORT — PLOT_DATA_V23 + executive summary (no training)

## 1. Method

`build_plot_data.py` reads four frozen JSON evidence files and emits `PLOT_DATA_V23.json` with four
series:

- **A**: five motifs × {K_geo v23, frozen Euclidean baseline, Stage-1, base_rq} hits@10, plus
  R@10/NDCG@10 where the named sources record them (v23; base_rq R@10 from issue868);
- **B**: per-motif conditional L2|L1, L3|L2 and first-loss L1/L2/L3/full (issue857 stage3);
- **C**: offline construction kernel/SVD/total/zero-curvature seconds vs hits@10 gain over the
  frozen Euclidean baseline (issue865 benchmark + issue857 delta_hits);
- **D**: base_rq 2,093, v23 mean 2,372.80 / best 2,497, the five v23 arms and the 21 completed
  external arms sorted by hits (issue869).

Every series item records its source JSON path; the file records the SHA-256 of all four sources.

## 2. Result

`PLOT_DATA_V23.json` (5/5/5 series rows; 5 v23 + 21 external arms) and
`EXECUTIVE_SUMMARY_V23.md` (CN+EN one-pager: headline numbers, Series A-C tables, the full sorted
external list). No metric is invented: baselines/Stage-1 record hits only in the named sources and
the JSON marks the unavailable R@10/NDCG@10 as null with the reason.

## 3. Verification

`test_plot_data.py`: **6 passed** — source hashes, every Series A/B/C/D number re-derived from the
four source JSONs, external ordering, and the summary headline numbers. No training; no edits to any
code tree or issue855..870 file.
