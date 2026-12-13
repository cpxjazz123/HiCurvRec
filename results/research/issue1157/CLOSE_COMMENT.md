Issue #1157 closed as documentation convergence.

- Reclassified #1156 in the new ledger to **NEGATIVE_VALID** without modifying
  original #1156 files. Export token L1 freeze passed (`0/9,922`,
  `stage2_changed=0`); behavioral L1 `10,410` is Stage3 generation behavior, not
  a token-table change. Full `1,857 <= 2,136` is therefore a valid negative.
- Recorded the core falsification: frozen L1 tokens do not freeze first-hop
  hits; L2/L3 prefix changes redistribute T5 beam behavior (`L1 -1,194`,
  `L2|L1 -0.035158`, `L3|L2 +0.049393`, `full -279`).
- Archived the full variant ledger and froze the v60 family/current curvature
  prefix-residual route. Reopening requires a new Stage2 mechanism plus
  per-query prediction dump; COUNT_ONLY alone is `ATTRIBUTION_UNDERPOWERED`.
- No Stage2/SID/Stage3/Stage4/R2, replay, rerank, or tuning was run.
- Evidence: `results/research/issue1157/`; source hash audit 5 files `bad=[]`.
