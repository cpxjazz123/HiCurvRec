# Issue #1157 verdict

**DOCUMENTATION_CLOSE / VALID_NEGATIVE.**

- `#1156` reclassified to **NEGATIVE_VALID** in the review ledger; original files
  are preserved unchanged.
- Token-level L1 freeze passed: `0/9,922` mismatch, `stage2_changed=0`,
  `rewritten_from_checkpoint=false`.
- Behavioral Stage3 result: L1 `10,410`, full `1,857 <= 2,136`; this is a valid
  negative, not an export failure.
- Core falsification: frozen token L1 does not freeze Stage3 first-hop hits;
  L2/L3 prefix changes redistribute T5 beam behavior.
- Full variant ledger recorded; v60 family and current curvature
  prefix/residual route are frozen.
- Reopening requires a new Stage2 mechanism and per-query prediction dump;
  COUNT_ONLY cannot support half-split attribution.
- No training, Stage4, R2, replay, rerank, or tuning was run.
- Source evidence hash check: 5 files, `bad=[]`.
