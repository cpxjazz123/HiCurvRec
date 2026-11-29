## #313 — result: the collapse is first observable after the aux activation; labels are broad, the budget object is stale

**Verified**: (a) the collision timeline — e50 0.80/0.75 (pre-aux transient), e500 **0.093/0.092**
(healthy), e550 **0.999/0.999** (49 epochs after the epoch-501 activation), final 0.973/0.953;
(b) the final state — L1 occupancy **1** distinct code, nearest-code distinct 1, mean max soft
0.99997, quant error 0.1245/0.1141, effective rank 6.25/6.00; (c) a read-only gradient replay at
the final state (fixed 2,048-pair batch): native 0.1233/0.1383, aux 0.0199/0.0366, cosine ≈0, the
aux/native ratio **0.16–0.26 vs the 2 % budget measured at init** (8–13×); (d) the frozen labels
are broad (172 L1, mean 38.7 legal L2, entropy 4.92/6.55 bits).

**Conclusion**: the SID was healthy at e500 and collapsed by e550; the aux branch is the only
change between the observations; the 2 % calibration object does not describe the activation-time
ratio; the exact intermediate trajectory and start epoch are unrecoverable (no intermediate
checkpoints). #311's historical L2 bottleneck cannot be tested with these degenerate SIDs and is
not attributable to #312.

**Falsifiable follow-up**: stop-gradient on the encoder for the aux branch (head still learns) —
prediction: baseline-level P/N/C (C ≈ 0.04–0.10) with the aux head's held-out L2 Top-1 ≈0.23; the
gradient arm reproduces the collapse (control). Probe hits on the degenerate label space are not
decoding gains. Evidence: `results/research/issue313/{ANALYSIS_313.json,analysis_313.py,VERDICT.md}`.
