# Issue #602 diagnosis

## Observed
- Gate A candidate: 2,355 / 24,772 hits, R@10 `0.095067`, below the 2,481 gate.
- Reference #579 (`graphwedge`, zero-diagonal signed Ricci v3): 2,610 hits.
- Paired against #579: 403 rows gained, 658 lost; net -255.
- SID gate passed: collision `0.063999`, L1/L2/L3 occupancy 232/255/256.
- First loss: L1 12,352; L2 8,188; L3 1,170; full-SID 707.

## Competing explanations
1. **Orthogonal readout removes the anisotropic shortcut but does not create
   new L1/L2 rank information.** The graph target is only 32-d; the previous
   unconstrained head could exploit it while the assignment space stayed
   low-rank. Forcing isometry raises `effective_rank` (6.28) but does not make
   the L1 prefix more separable.
2. **Curved assignment changes neighbourhood geometry without improving the
   SID's discriminative order.** The L2 occupancy is full, so collapse is gone,
   but L1 first-loss counts grow relative to #579; the product-metric code
   partition is not aligned with next-item utility.
3. **First A run's 0.573 collision was a scale bug**, not evidence about the
   mechanism: block RMS left 8-d vectors at norm sqrt(8), saturating the curved
   distance. The corrected block-norm scale produced a valid SID, so the
   negative recall is the mechanism-level result.

## Conclusion
The mechanism is implemented faithfully and passes the SID/Stage4 gates, but
fails gate A. Gate B (`graphm3`) was not started because A did not pass.
