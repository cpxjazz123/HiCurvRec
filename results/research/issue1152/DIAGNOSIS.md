# Issue #1152 diagnosis - wiring and identity gaps

## Findings

- `collapse_gate` existed in `v60_wiring.py` but the training loop never called
  it; `COLLAPSE_MIN_RATIO` was dead configuration.
- Direction gating used `cos < 0.9`, which accepts `cos=-1` (pure contraction);
  `direction_precheck`, `v60_wiring.direction_cosine` and `MODULE_CHECKS`
  reported different values.
- Six module hashes and the frozen-target SHA were stale or contradictory.

## Hypotheses

| id | explanation | status |
|---|---|---|
| H1 | The guard was implemented but not wired, so a collapse could pass silently. | SUPPORTED: source wiring test + epoch call |
| H2 | The signed direction gate accepted the contraction endpoint. | SUPPORTED: `direction_gate(-0.95)=False`, `direction_gate(0.95)=False` |
| H3 | SHA discrepancies are stale-bookkeeping, not mechanism output. | SUPPORTED: all final hashes match |
| H4 | Future Stage-2 recall improves. | UNTESTED (training forbidden) |

## Result

Direction cosine is **-0.518897**, absolute **0.518897** (<0.9); frozen target
SHA is **f1ea4cc2...**; non-absorbable ratios 0.985398/0.978257; P0 float64
**4.04e-20**; float32 boundary **1.34e-10**; collapse threshold **0.096239**.
No training.
