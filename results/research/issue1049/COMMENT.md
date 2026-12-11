Implemented U5 CATR first segment (no training); issue closed for white-box review.

- Five trees `TIGER_2018_graph{m3,ffl,wedge,m4,recip}_geokernel_u5_catr_rq` copied from `graphcoord/<m>_rq`; `model/*.py` 20/20 byte-identical, trainer diff only `ARM_NAME`.
- `catr.py` one shared SHA `344bb4a6…`: item-manifold cosine, bounded `exp(kappa*GAMMA*s)`, score z-score + `LAMBDA*kappa*s`, stable sort; `C0=1.0, GAMMA=1.0, LAMBDA=0.5, K=20, EPS=1e-12`; no legacy names/constants.
- Zero curvature and `LAMBDA=0` return the original top-10 bit-for-bit; kernels positive/bounded/finite for all-positive, all-negative and mixed `c`; synthetic rank-11 promotion and repeated-run determinism pass.
- Tests: m3 51, ffl 46, wedge 46, m4 48, recip 45 passed.
- `rerank.py` reads cached candidates (`query_item`, `candidates[item,score]`) and never runs the model. Phase 1 archive retains only top-10 items without scores, so passthrough reports `unavailable_no_candidate_scores`.
- `catr_headroom.json`: top-10 hits 1,778 / 1,769 / 1,981 / 2,021 / 2,136; top-20 and rank 11–20 **not computable** from archive (item_rank max 9, no candidate scores). Per the issue's headroom rule, no candidate is second-segment ready; a new run capturing top-20 candidates/scores would be needed.
- No Stage2/SID/Stage3/Stage4/replay/model rerun. Evidence `results/research/issue1049/`.
