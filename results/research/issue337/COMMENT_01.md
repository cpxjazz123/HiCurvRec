## #337 — result: the behavior-contrastive SID shares more behavior-positive prefixes, also on held-out edges

Bindings: R2 123 = beh_rq/dcb68899 (SID a4aae887), R2 119 = base (SID c2421a21); the 2018
sub-catalogue, the frozen splits and the #277 definitions; the archived groups, **not a
single-variable control** (the base's SID collision 0.0825 vs 0.0464).

The #308 values are verified exactly: the L1 positive share 0.1534394/0.0921605, the collision
0.0463616/0.0825438, the L1–L2 share 0.0581705/0.0359277. The sampled legal-negative L1 share
0.006976/0.008897 (the uniform expectation 0.007450/0.009135 — same direction, the sample gap).

Identical positive pairs (the anchor bootstrap): the L1 +0.06128 [+0.05716,+0.06560], the L1–L2
+0.02224 [+0.02010,+0.02450], the full +0.03153 [+0.02927,+0.03379]; the never→shared/shared→never
2,212/694, 689/138, 813/32. Conditional L2 given both L1 (1,589 rows): 0.5588 vs 0.5330 — the gain
is mostly L1 coverage. Legal negatives: the dcb shares less (the L1 −0.00192 [−0.00256,−0.00131]).

The 2018 behavior graph (the fixed 80/20 holdout, seed 42): the holdout L1 Δ **+0.03810
[+0.03415,+0.04200]**, the L1–L2 +0.00204, the full +0.00013 (n.s.); the fit L1 +0.04022 — the
held-out gain matches the exposed one (generalization, not memorization). The encoder spaces are not
absolutely comparable; the relative negative/positive separation is 1.297 (the dcb) vs 1.169 (the
base).

Conclusion: the behavior training organizes the prefixes around behavior positives (the L1-dominant)
and away from the legal negatives; the prefix change is not proven to cause the Stage3 recall.
Evidence: `results/research/issue337/`.
