## #1186 result: NEGATIVE_VALID / V63_PREFIX_LEAK

- Stage2: 1,000 epochs single-card, 9,922 unique four-code SID, G1 0/9,922,
  export L3 collision 0.1881.
- Stage3: 150 epochs count-only, n_eval 24,772; Recall@10 **0.06544**,
  NDCG@10 0.05112.
- Layer hits: L1 9,420; L2 2,716; L3 2,572; full **1,621**.
- Baseline full 2,136; delta **-515**; L1 below the 11,604 gate:
  `V63_PREFIX_LEAK`.
- No Stage4/R2/replay, no rerank or postprocess.
