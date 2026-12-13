# Issue #1145 - transition authorization request

## Requested

1. One inference-only candidate export using the frozen Phase 1 Stage3
   checkpoint (`e9d01a7f...`), frozen SID (`221404d6...`), 24,772 queries and
   beam 20.
2. Run the ceiling precheck on that dump (`headroom >= 300`, `hits@20 > 2,136`).
3. **Only if the ceiling passes**, run one inference-only rank-based curvature
   rerank comparison against:
   - the frozen Phase 1 baseline (`full=2,136`);
   - a degree-matched permutation prior with 3 fixed seeds x 200 permutations.
   Pass: `full > 2,136`, margin >= 8 hits, pooled `p < 0.05`.

## Not requested

- Stage2/SID/Stage3/Stage4 training, target changes, SID changes, replay,
  threshold scans, or a new Stage2 candidate tree.
- Any use of the closed Forman/L1 prefix channel.

## Authorization state

`AUTHORIZATION.json` is currently:

```json
{"status": "PENDING", "owner": null, "no_training": true, ...}
```

The owner may grant by setting `status: "GRANTED"` and `owner`. Until then,
`ceiling_precheck.py` refuses to consume a candidate dump; no inference has
been run for this issue.
