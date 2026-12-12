# Issue #1098 diagnosis - v39 pilot

## Trigger

#1097 fixed the v39 node-potential implementation (node-scalar gate, k64 target
construction, zero K diagonal).  #1098 is the approved single-card pilot.

## Hypothesis

| id | statement | status before run |
|---|---|---|
| H16 | Node potential keeps L1 loss <=100 and raises full above 2,136. | UNTESTED |
| H17 | Node-factor weights preserve relative neighbourhood order vs pairwise kernels. | UNTESTED |
| H18 | Any edge-weight structure remains harmful on recip. | UNTESTED |

## Six questions

1. **Problem:** reduce v38's L1 drift without a new parameter.
2. **Evidence:** v38 L1 -196; v39 uses node-factor weights only.
3. **Mechanism:** K_ij=exp(-(|c_i|+|c_j|)); only W'=W⊙K changes.
4. **Difference:** no pairwise curvature, two-hop, L1 prior, L3 bias/residual.
5. **Metric:** full >2,136; L1 loss <=100; full layer diagnosis.
6. **Knowledge if negative:** permanently stop edge-weight family.

Owner approval comment 2026-12-12T11:47Z approved v39 and removed the version
cap; count-only Stage3 accepted via #1098 protocol.
