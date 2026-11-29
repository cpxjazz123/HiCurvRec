# Issue #293 — diagnosis and pre-training answers

## The prior state (measured, reused)

* Behaviour supervision without curvature is the strongest 2018 arm: R@10 0.1036 vs 0.0845
  (issue290/goal record). Curvature inside the behaviour contrast is negative three times: 0.0801
  (per-pair distance), 0.0772 (aliased κ table), ΔP −0.0088 (curvature-weighted positives, #291).
* The L1 partition is governed by the Sinkhorn assignment and the data order (#290: P ceiling ≈0.09
  on the single-card transcription; #291: reweighting positives moved N/C, not P positively).
* #274's ranking channel proved a structural ceiling for the SID partition under a fixed contract.

## Competing hypotheses

* H1 (main): the graphlet role carries a geometric requirement — different roles need different
  curvature — and the only lawful place for it is the assignment cost (the Sinkhorn matrix), where
  the partition is actually decided. Prediction: the role-geometry cost changes the code assignment
  and the SID structure, and Stage3 moves relative to 0.1036.
* H2 (null): the role split is a correlate of degree/activity, not of geometry; the assignment cost
  distortion only reshuffles the Sinkhorn balance, leaving the SID structure and Stage3 unchanged.

## The six pre-training answers

1. Which problem: the 2018 SID partition does not yet exploit the role structure; prior curvature
   attempts put geometry in the wrong place (the contrast).
2. Evidence it is the cause: three negative contrast-side results and #290's partition finding.
3. Why this mechanism: the geometry enters the cost matrix the Sinkhorn balances, which is the
   measured governor of the partition; the Sinkhorn rule itself is untouched (§19h).
4. Substantive difference: geometry by graphlet role, in the assignment, with an exact off switch
   and an accuracy test against the reference distance — not a reweighting of the contrast.
5. Judging: Stage3 test_R@10 vs 0.1036 (paired), plus the SID collision/structure diagnostics.
6. Knowledge if it fails: whether the role geometry can move the partition at all (activation is
   measured) and whether the role split has any Stage3 value — a clean negative either way.
