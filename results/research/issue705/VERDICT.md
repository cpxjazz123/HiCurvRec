# Issue #705 verdict

## Acceptance checklist

| # | requirement | result | evidence |
|---|---|---|---|
| C1 | independent candidate tree, only ARM_NAME changed | PASS | `stage2_RQ-VAE/TIGER_2018_graphffl_maglap_rq`, `train_rqvae.py` ec886247… |
| C2 | mechanism-specific analytic/known/reference/gradient tests | PASS | `tests/test_maglap.py`; 44/44 suite |
| C3 | real 1-epoch entry and four-card DDP run | PASS | smoke entry PASS; official Stage2 4-rank run |
| C4 | Stage2 1000 epochs seed 42, SID metrics before Stage3 | PASS | `stage2_e03b2c…`; `stage2_metrics_r1.json` 64ca6f69… |
| C5 | Stage3 150 epochs/beam 20 | PASS | `Dec-06-2026_10-04-27`, 150/150 |
| C6 | Stage4 audit and six-piece R2 | PASS | audit PASS; `r2:genrec/372/`, 49 files |
| C7 | verdict against > 2,354 | PASS (negative) | 2,166; −188 |

## Mechanism activity evidence

- `maglap_alpha=1.0`, `maglap_flux_q=1`, `maglap_delta_norm=514.39`.
- Raw embedding imaginary block mean |v| = 6.94e-4, real block 3.65e-4; the
  complex phase is present, not a q=0 collapse.
- q=0 vs q=1 directed 3-cycle spectrum test: {0,3,3} vs {2−√3, 2, 2+√3}.
- Graph loss stable through the ramp (max 3.1e-4 at weight 0.02).

## Implementation faults found and corrected before the official run

1. `stage2_e5461…`: unclipped standardised coordinates (|x| up to 86) made the
   Huber graph loss reach 1e18. Fix: clip to [-5,5].
2. `stage2_af9c6a…`: DDP broadcast modified temporary tensors; ranks 1–3 kept
   uninitialised coordinate arrays and the loss reached 1e24. Fix: broadcast the
   kept `mag_coords` tensor itself; verified by the official stable run.

Both discarded runs are documented in `RUN_LOG.md`; neither is treated as a
scientific result.

## Result

| metric | value |
|---|---:|
| Stage3 hits | 2,166 / 24,772 |
| R@10 | 0.0874374294 |
| `S(ffl)` | 2,354 |
| delta | −188 |
| paired vs #700 R3 2,324 | −158 (344 gained, 502 lost) |

## Close checks

1. Production code implemented: yes.
2. Necessary tests executed: yes, 44/44.
3. Required training completed: yes, official Stage2 and Stage3.
4. Infra boundary respected: yes (`infra_drift.json` ok=true).
5. Executable work remaining: no; the negative result is complete.

## Decision

**COMPLETED** as a negative result. Magnetic Laplacian complex-phase coordinates
do not beat the calibrated ffl gate. H1 refuted, H0 supported. No parameter
tuning or rerun is performed.
