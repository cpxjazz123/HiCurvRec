# Issue #1165 - v61 valid-negative review and curvature-line freeze

## Outcome

`v61_l3diff_frozen12` is **NEGATIVE_VALID / V61_PREFIX_LEAK**. It is frozen:
no rerun, no tuning, no new training directory, no Stage3 rerank or postprocess.

Run evidence:

- Stage2 `stage2_3a6b5a07bf5543f583b08d8ab3032dce`, 1000 epochs, single card,
  G1 `0/0`, L3 collision `0.1854464826`.
- Stage3 150 epochs, `COUNT_ONLY=True`, `n_eval=24,772`:
  L1 `9,411` (first-loss `15,361`), L2 `2,645` (first-loss `22,127`),
  L3 `2,478` (first-loss `22,294`), full `1,636`, `R@10=0.0660423058`.
- Deltas vs Phase-1: L1 `-2,193`, L2 `-1,087`, L3 `-310`, full `-500`.
- L2|L1: `0.281054` (`-0.040559`); L3|L2: `0.936862` (`+0.189809`).

## Scientific conclusion

With L1 and L2 SID columns frozen bitwise (`0/9,922`), changing only the L3
target through the curvature heat-kernel difference still causes a severe
Stage3 first-hop prefix collapse (`L1 -2,193`). The L3|L2 improvement
(`+0.189809`) cannot compensate. This falsifies the v61 premise that a
double-frozen prefix plus an L3-only target is behaviorally safe.

## Evidence reconciliations

- Actual run source includes `53abacb83f` (G1 cwd) and `0307bf5d16` (unused
  graph imports), in addition to the `a41d93291b` base. Neither changes the
  mechanism or `model/*.py` 4/4.
- `V61_HYPOTHESIS.md` now records the audited signed weight
  `exp(-eta*kappa)`, matching the code and run.
- `KMeans random_state=42` is `NOT_AVAILABLE` because v61 skips reinitialization; `last_collapse_ratio` is `NOT_AVAILABLE` because
  the v60 shape collapse gate is absent.
- Launcher status `compile=true` vs trainer `compile=false` is resolved in
  favor of the trainer config/test_final; no compiled run was used.

## Next-route gate

Any future Ricci-Diffusion hypothesis must first explain, and make falsifiable,
why a change confined to L3 would move Stage3's first-hop L1 under a
bitwise-frozen L1/L2 table. Until then, the curvature line stays frozen.
