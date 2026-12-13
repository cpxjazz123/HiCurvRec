# Issue #1142 variant table

Phase 1 `recip` reference: full 2,136; L1 11,604; L2 3,732; L3 2,788.

| variant | full | L1 | L2 | L3 | full Δ | L1 Δ | fullΔ/L1Δ | L2\|L1 | L3\|L2 | recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v51b | 1776 | 9716 | 2814 | 2255 | -360 | -1888 | 0.1907 | 0.2896 | 0.8014 | 0.0716938 |
| v52 | 1957 | 10024 | 2889 | 2464 | -179 | -1580 | 0.1133 | 0.2882 | 0.8529 | 0.0790005 |
| v53 | 1725 | 8589 | 2521 | 2159 | -411 | -3015 | 0.1363 | 0.2935 | 0.8564 | 0.0696351 |
| v54 | 2013 | 10605 | 3286 | 2588 | -123 | -999 | 0.1231 | 0.3099 | 0.7876 | 0.0812611 |
| v55* | 1769 | 10342 | 2890 | 2247 | -367 | -1262 | 0.2908 | 0.2794 | 0.7775 | 0.0714113 |
| v56 | 1879 | 10143 | 2872 | 2368 | -257 | -1461 | 0.1759 | 0.2832 | 0.8245 | 0.0758518 |
| v58 | 1708 | 9074 | 2658 | 2141 | -428 | -2530 | 0.1692 | 0.2929 | 0.8055 | 0.0689488 |

`*` v55 is supplementary; the issue-requested six-variant set is v51b, v52, v53, v54, v56, v58.

Six-variant slope `fullΔ/L1Δ`: mean `0.1514`, range `0.1133–0.1907`; the `full ≈ 0.15×L1` relation holds as a rough empirical regularity, not a law.

## First-stage-only

| variant | gate | result |
|---|---|---|
| v57 | `|rho(Fhat,degree)|` | `0.966963` ≥ 0.9; no Stage2 |
| v59 | reassignment / degree-matched Jaccard | `0.515107` > 0.10; `0.859279` > 0.8; `UNSTABLE`; no training |
