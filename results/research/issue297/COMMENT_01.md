## #297 — offline falsification: the curvature does not separate true negatives from suspected false negatives

Per the issue's own §②/§⑥ gate, the mechanism's premise was tested offline before any training
admission. Design: per-user 50/50 time split; the early half in two windows (A direction, B
validation); legal uniform negatives (5 per early row, seed 42); a negative is a suspected false
negative iff it appears among the anchor's later transitions; the signal is the conditional BFS
curvature percentile (`weights_2018.npz`) under the pre-registered cells; the gate is the
directional AUC >= 0.55 on window B with the bootstrap CI lower bound > 0.50.

| quantity | value |
|---|---|
| windows (rows A/B/late) | 34,555 / 26,414 / 70,868 |
| negatives measured (A/B) | 2,021 / 1,705 |
| suspected false-negative share (A/B) | 30.33 % / 30.32 % |
| direction (window A) | AUC_high 0.4773 → LOW |
| validation (window B) | **AUC 0.5092**, 95 % CI **[0.4793, 0.5405]** |

**The validation AUC is 0.509 with the CI entirely below the 0.55 threshold and its lower bound
below 0.50** — no meaningful separation exists. The negative-bias mechanism cannot be admitted; the
downstream stays untested per §⑥.

This is the eighth curvature-signal placement under the 2018 contract, and the falsification is now
established *before* spending a training budget. Evidence: `results/research/issue297/`
(`RUN_LOG.md`, `STUDY_297.json`, `VERDICT.md`).
