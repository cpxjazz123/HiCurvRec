# Issue #725 verdict — RecipDualGeometryRQ

| item | requirement | actual | verdict |
|---|---|---|---|
| provenance | copy from frozen recip baseline | copied; target/VQ unchanged | PASS |
| tests | dual distances, gate, endpoints, gradients, 5+ mutations | 41 passed, 5+ mutants, DDP OK | PASS |
| Stage2 | 1000 epochs, four ranks, seed 42 | `stage2_e1b58fc5…`, 1000/1000 | PASS |
| gate activation | report gate distribution and both experts | gate mean 0.0141; hyperbolic share 0.0; neg 46.71, pos 0.887 | **FAIL (mechanism collapse)** |
| Stage3 | 150 epochs, beam 20, same-run trace | 150/150 | PASS |
| target | >= 2,402 | **2,093** | FAIL (valid negative) |
| Stage4 | PASS, archive_ready, issues=[] | PASS, true, [] | PASS |
| R2 | six pieces | `r2:genrec/379/` | PASS |

## Interpretation

The dual-geometry gate did not preserve both experts: it collapsed to the
spherical expert (gate mean 0.0141, hyperbolic share 0.0). The hyperbolic
expert's loss remained ~46.7 versus ~0.887 spherical, so the gate's optimum is
the boundary. Stage3 2,093 is 309 below the calibrated gate and effectively
equal to `base_rq` (2,093); it is not evidence that dual geometry helps recip.

This is a valid negative mechanism result under the frozen protocol. No tuning,
rerun, multi-seed, or ablation is allowed. The issue is complete; the next recip
mechanism is a separate campaign decision.
