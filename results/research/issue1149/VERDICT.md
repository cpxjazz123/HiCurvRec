# Issue #1149 verdict

## Acceptance

| requirement | result | evidence | verdict |
|---|---|---|---|
| clean precheck, no KeyError | precheck exits 1 with explicit `INERT_READOUT`; no KeyError | `offline_precheck.log` | PASS |
| hashes/pytest consistent | final hashes recomputed; **12 passed** | `MODULE_CHECKS.json`, `pytest_v60.log` | PASS |
| half-split wiring | `half_split_components`, `permuted_u`, trainer arm selection; no training | code + tests | PASS |
| L1 SID equality | **0/9,922 mismatches** | `offline_precheck.json` | PASS |
| real optimizer step isolation | L1 tokens and L1 codebook unchanged after `optimizer.step()` | `tests/test_v60_shape.py` | PASS |
| model reference | 4/4 byte-identical to `euclidean_5motif/.../model` | test | PASS |
| item activation disclosure | valid 76.998%, all 15.924%; clip 0.099217 | `offline_precheck.json` | PASS |
| readout absorbability | **0.096767 < 0.10** | `offline_precheck.json` | **FAIL** |
| training | none; forbidden | `RUN_LOG.md` | PASS |

**Conclusion: `INERT_READOUT`.** The evidence-chain repairs are complete, but
the mechanism fails its pre-registered readout-absorbability gate. No training,
tuning, SID change, or Stage3 rerank is performed. This is a valid negative
mechanism result, not an implementation failure.

## Closing checks

1. Production/evidence code implemented: **YES**.
2. Tests executed: **YES** (12 passed, exit 0).
3. Required training: **NONE** (issue forbids).
4. Infra boundary: **FROZEN**; only the candidate tree and evidence changed.
5. Remaining authorized task: **NONE**; the contract's failure branch is
   `INERT_READOUT`.

## Correction (Issue #1150)

The earlier `INERT_READOUT` was caused by a polarity inversion. The correct
gate is the **non-absorbable** ratio >=0.10; the measured values are
0.935578 (first minibatch) and 0.903233 (1,024 valid items), so the mechanism
is **READOUT_PASS**, not inert. See `CORRECTION_1150.md`.
