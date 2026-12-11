# Issue #1049 — U5 CATR first segment

## What was implemented
- Five trees `TIGER_2018_graph{m3,ffl,wedge,m4,recip}_geokernel_u5_catr_rq`, copied file-by-file from
  `graphcoord/TIGER_2018_graph<m>_rq`; `model/*.py` 20/20 byte-identical, trainer diff is only `ARM_NAME`.
- `catr.py` (5 copies, SHA `344bb4a6137c…`): item-manifold cosine similarity, bounded kernel
  `exp(kappa*GAMMA*s)`, score z-normalisation, fused `z + LAMBDA*kappa*s`, stable descending order.
  Constants `C0=1.0, GAMMA=1.0, LAMBDA=0.5, K=20, EPS=1e-12`.
- Zero curvature (`sum|c|=0`) and `LAMBDA=0` return the input ranking bit-for-bit.
- `rerank.py`: applies CATR to cached candidate records (`query_item`, `candidates[item, score]`) without
  running the model; archived Phase 1 traces have no candidate scores, so it passes the original top-10
  through and reports `unavailable_no_candidate_scores`.
- `scripts/catr_headroom.py`: read-only scan of a trace; top-20/rank 11–20 only when a candidate file exists.

## Tests (per tree, `genrec_env_v2` python3.9)
| tree | result |
|---|---|
| m3 | 51 passed in 8.32s |
| ffl | 46 passed in 7.72s |
| wedge | 46 passed in 8.06s |
| m4 | 48 passed in 7.85s |
| recip | 45 passed in 7.77s |

Covered: zero-curvature identity, zero-lambda identity, kernel positivity/bound/finiteness for all-positive,
all-negative and mixed `c`, synthetic rank-11 promotion, model/trainer zero-diff, five-tree `catr.py` SHA and
constant agreement with no legacy names, and bitwise determinism on repeated calls.

## Headroom (Phase 1 archived traces, read-only)
| motif | top-10 hits | top-20 | rank 11–20 | status |
|---|---:|---:|---:|---|
| m3 | 1778 | n/a | n/a | no candidate scores retained |
| ffl | 1769 | n/a | n/a | no candidate scores retained |
| wedge | 1981 | n/a | n/a | no candidate scores retained |
| m4 | 2021 | n/a | n/a | no candidate scores retained |
| recip | 2136 | n/a | n/a | no candidate scores retained |

The Phase 1 `decode_trace_table.csv` stores only the target's rank inside the final top-10 (`item_rank <= 9`)
and the prediction JSONL keeps ten items without scores. Top-20 recall and rank 11–20 headroom are therefore
not computable from archive; **no candidate is second-segment ready** under the issue's headroom rule.
No Stage2/SID/Stage3/Stage4, no model rerun and no replay were performed.

## Acceptance
1. five trees and `model/*.py` 20/20 zero diff — PASS;
2. one `catr.py` SHA, identical constants, no legacy constants — PASS;
3. zero curvature / zero lambda bitwise identity — PASS;
4. bounded finite kernel and synthetic promotion — PASS;
5. repeated rerank bitwise identical — PASS;
6. target/SID/training path unchanged; no formal run — PASS;
7. `catr_headroom.json` covers five motifs; top-20 unavailable from archive and reported explicitly.
