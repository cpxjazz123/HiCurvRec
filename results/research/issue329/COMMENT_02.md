## #329 — result: no stable product-geometry support from the 2018 training graph

Read-only audit (two temporal halves, 200k triples per window; the paper-style triangle curvature
with BFS hop distances; the degree-preserving randomisation control; the scale fit on window1 and
frozen on window2):

| window | positive share | negative share | mean |
|---|---|---|---|
| window1 | 3.97 % | 96.03 % | −0.940 |
| window2 | 4.86 % | 95.14 % | −0.927 |
| control (degree-preserving) | **7.30 %** | 92.70 % | −0.890 |

The hop-distance estimator is discrete-saturated (quantiles all −1.0; the distribution is {−1,
+0.5}); the observed positive-curvature share is **below** the degree-preserving null (3.97–4.86 %
vs 7.30 %), so the graph is not more positively curved than chance; the H×S candidate comparison is
partly circular (the mixture share set by the observed share). No candidate is selected.

**Conclusion**: no evidence for a stable product geometry on this estimator; per the acceptance
rule, no mechanism training follows. A proper test would need the paper's weighted distance scale
(the graph's original distances or embedding-induced metrics), absent from the current assets. The
existing BFS proxy (#291) is a different quantity. No training/decoding changes; #308/#323's
per-SID records remain the only decoding evidence and do not transfer to this geometry question.
Evidence: `results/research/issue329/{ANALYSIS_329.json,analysis_329.py,VERDICT.md}`.
