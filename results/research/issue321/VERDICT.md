# Issue #321 — VERDICT

## Setup

Seven protocol-comparable 2018 models; the original beam/legal codes/data/ranking frozen; the
archived target_rank reproduced first (0 mismatches on the aggregate R@10; the per-model replay
rank check in REPLAY_321.json). Diagnostic: when the true L1 survived and the true L2 was legal but
pruned, the true L2 prefix is forced into the last beam slot (beam size kept), with the cumulative
score from the true-L1 beam, then decoding continues normally (no L3 forcing, no mapping change).
The diagnostic uses ground truth; it is not R@10 and not an algorithmic gain or a strict bound.

## Results

| model | L2-pruned rows | injected | converted hits | lost | hit rate on pruned (orig → forced) | curvature-covered share |
|---|---|---|---|---|---|---|
| base | 6,050 | 6,050 | 0 | 0 | 0 → 0 | 99.75 % |
| rq | 5,149 | 5,149 | 0 | 0 | 0 → 0 | 99.77 % |
| beh/2ad | 7,213 | 7,213 | 0 | 0 | 0 → 0 | 99.83 % |
| beh/dcb | 7,329 | 7,329 | **4** | 0 | 0 → 0.00055 [0.00013, 0.00110] | 99.73 % |
| rgeo | 6,103 | 6,103 | 0 | 0 | 0 → 0 | 99.64 % |
| brM2 | 6,448 | 6,448 | 0 | 0 | 0 → 0 | 99.77 % |
| brLH | 6,546 | 6,546 | 0 | 0 | 0 → 0 | 99.63 % |

* **The observable repair space after L2 pruning is ~zero**: 4 converted hits in ~45k pruned rows
  across the seven models (0.055 % in dcb, 0 elsewhere); the official R@10 is unchanged.
* **The curvature-covered share is ~99.7 %** of the pruned rows — the pruned samples are not a
  curvature-coverage problem; the binding constraint is downstream (the true L3 / final SID / item
  ranking), not the L2 step.
* The forced-L2 continuation keeps the original scores, so the repaired prefix competes fairly; it
  still does not reach the item — the L2 repair alone is not recoverable.

## Conclusion

Restoring the true L2 prefix buys no measurable downstream recovery in these models. A single
mechanism aimed at the L2 step is **not worth proposing** on this evidence: the coverage is
already near-complete and the repair yield is ~0; the next lever (if any) is the L3/final-SID
stage, outside this Issue's diagnostic. The numbers are diagnostic only (ground-truth injection);
no claim of algorithmic gain, no change to the official pipeline.

Artifacts: `REPLAY_321.json`, `replay_321.py`.
