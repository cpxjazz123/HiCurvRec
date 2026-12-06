## #748 — protocol repaired; v3 still below target

Stage3 clean MCP rerun (per-rank **1024**, global **4096**, 4×DDP, 150 epochs, beam 20, seed 42):

**2,466 / 24,772** (R@10 **0.0995478766**, R@5 0.0796867431).

| comparison | delta |
|---|---:|
| #746 invalid batch4096 run (2,332) | **+134** |
| baseline #501 (2,451) | +15 |
| K_geo v1 #741 (2,478) | −12 |
| #579 (2,610) | **−144** |

The previous 2,332 was an underfit/inauditable run: 4× fewer optimizer steps and no valid checkpoint handoff. With the fixed protocol the same v3 kernel recovers +134 but still does not beat v1.

Archive path now fully green: same-run trace with **0 rank mismatches**, Stage4 **PASS** (`archive_ready=true`, `issues=[]`), R2 **`r2:genrec/389/`**.

First loss: L1 11,989 / L2 8,120 / L3 1,370 / full 827; conditional L2|L1 0.364781, L3|L2 0.706198. Paired vs v1: gained 437 / lost 449.

Decision: v3 is not viable for four-motif migration. v4 should decouple edge **rank** from **amplitude** — curvature-only monotone score plus a fixed monotone marginal calibration — without a second multiplicative kernel or the `+1` residual head.
