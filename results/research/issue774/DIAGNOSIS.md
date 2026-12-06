# Issue #774 diagnosis — no new mechanism, locked full run

## Why this issue does not design a mechanism
Issue #773 already produced and audited the directed K_geo FFL implementation; issue #774 is
the second segment that authorizes the full Stage2/3/4 measurement. The skill's root-cause
step therefore applies to the *research line*, not to a new code change: the observed
phenomenon is that plain gated FFL never passed the `#700` reference (best 2,324; mean
2,279), while the other four motifs reached their gates. The candidate explanation is that
the ffl motif carries directed structure that the undirected symmetrisation destroyed.

## Competing hypotheses
- H3: the directed non-symmetrised motif plus the signed-curvature kernel supplies the
  missing signal (predicts > 2,279).
- H4: direction is not the missing signal (predicts ≤ 2,279); then the next attempt must
  change how the kernel acts on the target, not the motif direction.

Both are distinguishable by the single frozen measurement; no tuning is allowed between them.

## Evidence available before Stage3
- `results/research/issue773/PROVENANCE.json` and `REPORT.md`: 43 tests, 4-rank DDP kernel
  smoke, zero-curvature bit identity, asymmetric edges 135,118.
- Stage2 run `stage2_3e15705f89f74534b43ca5f4e30f0794`: exit 0, 1000 epochs, world 4,
  per-rank 1024, target digest `6ce3feee…`, SID sha `d2e901be…`, raw 3-code collision
  0.025096, coverage 0.693711.
- No Stage3 generation exists for this arm, so the headline metric is UNTESTED.

## Six pre-training questions
1. **Problem**: ffl is the fifth and last motif without a passing result; the gate is
   `> 2,279.00` from the `#700` three-run mean.
2. **Evidence it is the failure cause**: `#700` shows the undirected ffl family is stable
   but below the gate; `#683`'s directed-curvature attempt reached 2,321 but still failed the
   re-evaluated threshold. The distinguishing implementation delta here is *direction*
   (no `0.5(A + Aᵀ)`), not another hyper-parameter.
3. **Why the mechanism can act on it**: the target coordinates come from the asymmetric
   diffusion of the directed motif; directed edges encode user→item asymmetry that
   symmetrisation averages away.
4. **Substantive difference from past attempts**: `#683` kept a different kernel/spectral
   route; this target is the locked rank-32 stable-SVD of the directed `s = D_out^{-1/2}w`,
   `g = s + 0.5 s²` with the v9 signed-curvature kernel.
5. **Judgement metric**: Stage3 hits over 24,772 rows, strictly `> 2,279.00`; all secondary
   metrics in C6 reported.
6. **Knowledge if it fails**: H3 is refuted and H4 supported; the next ffl attempt must
   change the kernel's action on the target rather than re-testing direction.

No new mechanism is designed, so no mechanism-targeted local validation beyond the already
recorded issue #773 evidence and the fresh SID gate is needed before Stage3.
