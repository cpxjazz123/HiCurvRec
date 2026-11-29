## #321 — result: the L2-pruned samples have ~zero recoverable yield from L2 repair alone

Diagnostic (ground truth, not R@10): when the true L1 survived and the true L2 was pruned, the true
L2 prefix was forced into the last beam slot with the original cumulative scores, then decoding
continued (no L3 forcing, no mapping change); seven models, archived target_rank reproduced.

| model | L2-pruned rows | converted | hit rate on pruned (orig → forced) | curvature-covered share |
|---|---|---|---|---|
| base | 6,050 | 0 | 0 → 0 | 99.75 % |
| rq | 5,149 | 0 | 0 → 0 | 99.77 % |
| beh/2ad | 7,213 | 0 | 0 → 0 | 99.83 % |
| beh/dcb | 7,329 | **4** | 0 → 0.00055 [0.00013, 0.00110] | 99.73 % |
| rgeo | 6,103 | 0 | 0 → 0 | 99.64 % |
| brM2 | 6,448 | 0 | 0 → 0 | 99.77 % |
| brLH | 6,546 | 0 | 0 → 0 | 99.63 % |

**4 converted hits in ~45k pruned rows**; the curvature-covered share is ~99.7 % — the pruned
samples are not a coverage problem; the binding constraint is downstream (L3/final SID/item
ranking). A single mechanism aimed at the L2 step is **not worth proposing** on this evidence; the
diagnostic is not an algorithmic gain and does not enter R@10.
Evidence: `results/research/issue321/{REPLAY_321.json,replay_321.py,VERDICT.md}`.
