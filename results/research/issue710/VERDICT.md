# Issue #710 verdict

## Acceptance checklist

| # | requirement | result | evidence |
|---|---|---|---|
| C1 | provenance: baseline Git SHA + per-file SHA | PASS | `PROVENANCE.json` |
| C2 | c=0 loss bitwise baseline; theta grad nonzero | PASS | `test_geodesic.py` |
| C3 | exp/log inverse, continuity, distance properties, clamps | PASS | `test_geodesic.py` |
| C4 | both curvature directions; 5 mutations | PASS | `test_geodesic.py` |
| C5 | real 4-rank DDP smoke | PASS | `issue710_ddp.log`, `DDP_OK world=4` |
| C6 | Stage2 1000 epochs, four ranks, seed 42; SID metrics first | PASS | `stage2_46454e…` |
| C7 | Stage3 150/beam 20; Stage4 PASS; R2 six pieces | PASS | `Dec-06-2026_11-02-24`; audit; R2 374 |
| C8 | report deltas and activation | PASS | `REPORT.md`, `stage3_analysis.json` |

## Activation

- c init 0 → final **0.0002631575**.
- Positive branch 1,499 calls; negative 0; zero 1,501.
- `c_grad` nonzero at the first active epoch (2.68e-3), then zero: the exact
  geodesic distance has no linear curvature term, so the learned c stalls at a
  tiny value. This is the issue's `c≈0` negative branch.

## Result

| metric | value |
|---|---:|
| hits | 2,105 / 24,772 |
| R@10 | 0.0849749717 |
| S(recip) | 2,162 |
| delta | **−57** |
| vs baseline 2,132 | −27 |
| vs base_rq 2,093 | +12 |

Paired vs baseline: 380 gained / 407 lost. First loss: L1 13,703, L2 7,397,
L3 881, full SID 686; conditional L2|L1 0.3317, L3|L2 0.7601.

## Close checks

1. Production code implemented: yes.
2. Necessary tests executed: yes, 44/44 + 4-rank DDP smoke.
3. Required training completed: yes, official Stage2 and Stage3.
4. Infra boundary respected: yes (infra snapshot comparison before commit).
5. Executable work remaining: no; valid negative result.

## Decision

**COMPLETED (negative).** H1 refuted, H0 supported. c≈0 and Stage3 < 2,162;
no tuning or rerun.
