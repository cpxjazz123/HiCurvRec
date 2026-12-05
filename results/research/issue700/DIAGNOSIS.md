# Issue #700 diagnosis

## Observation

The ffl reference is one Stage3 generation (`Dec-02-2026_21-47-21`, 2,304 hits,
R@10 = 0.09300823510414985). #683 is 2,321 hits, 13 below `S(ffl) = 2,334`.
The m3 baseline calibration (#653) measured a same-configuration range whose
maximum was 101 hits below a single first draw, so a one-draw reference is not
automatically a stable threshold.

## Competing explanations

- H1: non-bitwise-deterministic training (sparse propagation, four-rank
  reductions, scatter/atomic ordering, cuBLAS workspace) makes one draw an
  unrepresentative sample of the same configuration.
- H0: the single draw is representative; the 2,304 value sits in a tight band and
  the #653 effect is specific to m3's mechanism.

## Low-cost evidence already available

- R2 entry 205 binds the exact source and target hashes; all frozen source files
  and `motif_ffl_coords.npz` still match (see RUN_LOG.md).
- The frozen trainer explicitly configures `CUBLAS_WORKSPACE_CONFIG=:4096:8`
  precisely because sparse arms drift; `contract.launch_env` documents that
  measured drift. This supports H1 for the family.
- No checkpoint of the original run contains a second independent draw, so the
  only way to distinguish H0/H1 for ffl is the three authorized reruns. Lower
  cost proxies (SID re-analysis, decode replay) measure one draw, not run-to-run
  training variance.

## Six pre-training questions

1. What exact problem? A possibly inflated single-draw ffl baseline makes #683's
   13-hit deficit ambiguous.
2. Evidence it causes the failure? Same-family drift is documented and m3 showed
   a 101-hit single-vs-rerun drop; ffl is untested.
3. Why do three reruns act on it? They directly sample the same-configuration
   distribution.
4. Substantive difference from prior work? This is an explicit issue-authorized
   repeated measurement, not a new mechanism; it changes the reference estimate,
   not the model.
5. Metric for resolution? Three complete runs and a fixed max+30 rule.
6. Knowledge if still ambiguous? We obtain the measured ffl run-to-run range and
   either a corrected gate or evidence that the 2,304 draw was stable.

## Remaining uncertainty

Three draws still do not estimate a distribution precisely; the issue fixes the
decision rule (max + 30) and requires disclosing span > 150 as uncertainty.
