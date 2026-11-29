# Issue #322 — VERDICT

## Setup

Seven protocol-comparable 2018 models; #321's restoration samples (true L1 kept, true L2 pruned at
step 2 forced into the last beam slot with its true score). The funnel per group and a forced-L3
variant (the true L2 and L3 both injected, fixed beam, original scores, normal merge/mapping). The
diagnostic uses ground truth; it is not R@10 and no gain is claimed.

## Stage funnel on the L2-restored samples

| model | L2-pruned | true L3 legal & candidate | L3 in beam | SID in final 20 | item Top10 (L2 only) | item Top10 (L2+L3 forced) |
|---|---|---|---|---|---|---|
| base | 6,050 | 6,050 | 104 | 67 | 0 | 0 |
| rq | 5,149 | 5,149 | 177 | 89 | 0 | 0 |
| beh/2ad | 7,213 | 7,213 | 66 | 49 | 0 | 0 |
| beh/dcb | 7,329 | 7,329 | 315 | 222 | 4 | 4 |
| rgeo | 6,103 | 6,103 | 168 | 113 | 0 | 1 |
| brM2 | 6,448 | 6,448 | 194 | 115 | 0 | 0 |
| brLH | 6,546 | 6,546 | 157 | 106 | 0 | 0 |

* **The true L3 is the top-1 continuation given the true L2 prefix in every group** (the L3 rank
  median 0.0; the code-only rank the same) — the L3 step is not a ranking problem once the L2
  prefix is present.
* Yet the L3 extension rarely enters the beam (66–315 of 5–7 k) and the SID rarely reaches the
  final 20 (49–222) — because the forced L2 prefix carries the *original* (low) cumulative score and
  sits in the last beam slot; the tie-breaking scores, not the prefix legality, gate the funnel.
* The item Top10 is ~0 even with L2+L3 forced (only rgeo gains one row): the beam-merge score of
  the true prefix remains the binding constraint.

## Coverage semantics (do not conflate)

* #321's "curvature-covered share" (~99.7 %) = the anchors present in #312's training pair table
  (the coverage of the curvature/cooc *statistics* over the sample anchors).
* #320's "coverage" (15–29 %) = the rows where *all compared candidate prefixes* had a pair-derived
  score; a stricter denominator. The two quantities measure different things and cannot be used
  interchangeably.

## Conclusion and next-mechanism judgment

The remaining failures after L2 restoration are **score-calibration/merge** failures of the true
L2 prefix (it was pruned because its score fell below the 20th beam), not L3-ranking or legality
failures. Since #320 showed no stable training-graph signal that would lift the true L2's score
above its competitors, there is **not enough basis for a single follow-up mechanism** from this
diagnostic; any next step would have to change the scoring of the L2 prefix itself (a model-level,
not retrieval-graph, intervention), which this line of evidence does not support. The ground-truth
injection numbers are diagnostic only.

Artifacts: `REPLAY_322.json`, `replay_322.py`.
