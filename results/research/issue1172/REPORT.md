# Issue #1172 - v63 hypothesis and Stage3 SHA closure

## Fixed

- `results/research/issue1171/TOOL_CHAINS.json` records the actual
  `stage3_T5Train/train_HG-Rec.py` SHA
  `80bf54f1e165b6dc872dc62388e656240448ca282ae599ce6971c12042104f24`
  and beam-search SHA `e4a788da...`.
- The trainer SHA equals `test_final.stage3_trainer_sha256` from v62.

## Submitted hypothesis

`V63_HYPOTHESIS.md` / `V63_GATE.json`: **cell-locked curvature suffix transport**.

- v62 leak is a `5,586`-row L3 suffix perturbation (17.51% of Stage3 target
  events), not the literal 155-row target edit; H1 is refuted, H2/H3 supported.
- v63 applies the signed Forman heat-kernel target only to order rows inside
  each frozen `(L1,L2)` cell; every cell's complete suffix multiset remains
  Phase 1. L1/L2 assignments and the codebook cost are untouched.
- Zero flow is a bitwise `T0` / four-code SID copy.
- Prototype and zero-flow tests are under `v63_operator.py` and `tests/`;
  log: 10 passed.
- Falsifier: `L1 >= 11,604` and `full > 2,136`; otherwise prefix leak/negative.

## Boundary

No training, rerun, tuning, Stage3 rerank/postprocess, Stage4 or R2. v62 stays
frozen; the tracker can close because the requested hypothesis and SHA are now
present.
