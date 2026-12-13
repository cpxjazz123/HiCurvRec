# Issue #1141 diagnosis

## Stopped predecessor

Issue #1140 (v58 degree-orthogonalized Forman target) was a valid NEGATIVE:
`full=1,708`, `L1=9,074`, `L2=2,658`, `L3=2,141`, `L2|L1=0.292925`,
`L3|L2=0.805493`, first-loss L1 `15,698`. The issue stops v58 without tuning and
moves the mechanism to the L1 assignment side.

## Contract supplements

1. **Degree confound.** The implementation uses `F_orth` residualized within
   unordered degree strata, not raw `F`. The signed cut cost has
   `rho(c, d_i+d_j)=0.051238 <= 0.3` on the frozen graph. Raw Forman was
   `-0.967` (v58 identity), so raw weights would have been rejected.
2. **Identifiability controls.** The diagnostic adds a global weight
   permutation and a within-degree-stratum permutation. It reports both own-cut
   and original-cut reductions, plus moved-set Jaccard.
3. **Reassignment bound.** Production `gate=True` falls back above 0.10
   reassignment; the diagnostic uses the same 0.10 upper bound and reports the
   degree/component distribution of moved items.
4. **Closed-form eta and integration point.** `eta = mean nearest squared
   distance / mean cut cost = 59.359652`. Integration is a post-training L1 hard
   partition refinement, before the L4 collision extension; `eta=0` and uniform
   curvature return the Phase 1 L1 labels bitwise.
5. **L2/L3.** Only column 0 is replaced; L2/L3 tokens are never passed to the
   curvature module.

## Offline result

- Active items 2,052; graph edges 3,578; base L1 unique 250.
- Curvature: reassigned `1,057/2,052 = 0.515107`; cut reduction `0.558508`.
- Global shuffle: reassigned `0.509259`; own-cut reduction `0.532488`;
  Jaccard(moved)=`0.763423`.
- Degree-matched shuffle: reassigned `0.515107`; own-cut reduction `0.489140`;
  Jaccard(moved)=`0.859279`.
- Curvature advantage over the best control: `0.026020`, but the reassignment
  is five times the 0.10 upper bound and the moved sets overlap heavily with
  the controls.
- Curvature consistency: moved items have mean incident `Fhat=-0.030727`
  (active `0.0`) and `69.63%` lie in the top active quartile; this is a real
  but non-identifying tilt, not enough to separate the moved set from the
  degree-matched control (`Jaccard 0.859`).

The mechanism is **UNSTABLE**: the apparent cut reduction is mostly a generic
non-uniform cut re-partition, not a curvature-specific L1 signal. Per the
pre-registered rule, no training is started and no threshold is tuned.
