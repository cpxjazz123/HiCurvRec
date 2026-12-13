# Issue #1149 diagnosis - evidence chain, not a new mechanism

## Prior failure

#1148's mechanism math was mostly implemented, but its evidence chain had:
- a `KeyError: 'delta'` between `offline_precheck.py` and `shape_mode.py`;
- `MODULE_CHECKS.json` hashes and pytest counts that did not match the files;
- no same-run half-split wiring, no L1/SID equality check, no real optimizer
  step, and the wrong model reference (baseline instead of euclidean_5motif);
- missing item activation and readout absorbability disclosure.

## Hypotheses

| id | explanation | status |
|---|---|---|
| H1 | The evidence failures are bookkeeping/interface faults, not a new mechanism failure. | SUPPORTED |
| H2 | The owner-corrected per-item target is non-inert at the component level. | SUPPORTED (15 active components, 1,580 active items) |
| H3 | A linear readout can absorb the per-item shape target from `r` (absorbability >=0.10). | **REFUTED** (0.096767) |
| H4 | Future Stage-2 `L2|L1`/`full` improves. | UNTESTED (training forbidden) |

## Result

All evidence-chain repairs pass, but the readout absorbability gate fails:
`1 - ||Delta-W*r||/||Delta|| = 0.0967667 < 0.10`. Per the contract this is
`INERT_READOUT`: no training, no tuning, no Stage3 reranking. This is a valid
negative mechanism result and is recorded rather than hidden.
