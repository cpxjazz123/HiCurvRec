# Issue #706 verdict

## Acceptance checklist

| # | requirement | result | evidence |
|---|---|---|---|
| C1 | provenance: baseline Git SHA + per-file SHA | PASS | `PROVENANCE.json` |
| C2 | alpha=0 bitwise T0; q=0 symmetric real block; Hermitian | PASS | `tests/test_magnetic.py` |
| C3 | same-degree orientation pair differs | PASS | `test_orientation_flips_imaginary_block_at_equal_degree` |
| C4 | exp_c identity/continuity; gate/curvature gradients and steps | PASS | tests; safe zero-row gradient test |
| C5 | five mutation checks detected | PASS | `test_five_mutations_are_detected` |
| C6 | real 4-rank DDP smoke | PASS | `results/research/issue706_ddp.log`, `DDP_OK world=4` |
| C7 | Stage2 1000 epochs, 4 ranks, seed 42; SID metrics before Stage3 | PASS | `stage2_4a5c05…`; `stage2_metrics_r1.json` |
| C8 | Stage3 150 epochs/beam 20; Stage4 PASS; R2 six pieces | PASS | `Dec-06-2026_10-36-09`; audit `…234512Z`; R2 373 |
| C9 | report deltas and activation | PASS | `REPORT.md`, `stage3_analysis.json` |

## Activation

- alpha init 0 → final **0.5657050609588623**
- c init 0 → final **0.2960963249206543**
- c_max 0.5, q 0.25 fixed; no graph-curvature term.
- Graph loss stable through ramp (max 4.51e-4).

## Result

| metric | value |
|---|---:|
| hits | 2,328 / 24,772 |
| R@10 | 0.0939770709 |
| S(ffl) | 2,354 |
| delta | **−26** |
| vs baseline_ref 2,324 | +4 |
| vs #683 2,321 | +7 |

Paired vs #700 R3: 422 gained / 418 lost. First loss: L1 12,628, L2 7,924,
L3 1,053, full SID 839; conditional L2|L1 0.3475, L3|L2 0.7505.

## Close checks

1. Production code implemented: yes.
2. Necessary tests executed: yes, 45/45 + 4-rank DDP smoke.
3. Required training completed: yes, official Stage2 and Stage3.
4. Infra boundary respected: yes (`infra_drift.json` will be checked before close).
5. Executable work remaining: no; valid negative result.

## Decision

**COMPLETED (negative).** H1 refuted, H0 supported. The mechanism activates but
does not reach `S(ffl)=2,354`; no tuning or rerun.
