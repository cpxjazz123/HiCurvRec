# Issue #589 verdict — DualGeoSpecRQ

## Outcome

**Gate A: PASS** at **2,512** hits.  **Gate B: FAIL** at **2,396** hits.

| gate | hits | line | delta | result |
|---|---:|---:|---:|---|
| A graphwedge | **2,512** | 2,481 | **+31** | **PASS** |
| B graphm3 | **2,396** | 2,468 | **−72** | **FAIL** |

The dual target is built from the same calibration and the dual head is wired
into Stage2.  Graphm3 improves by **+30** over #579 (`2,366`), but remains 72
below the gate; graphwedge passes but is 98 below #579.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_d67c27632de54c1f9f925f8160f23cf9` |
| SID SHA256 | `4a974b848753a85fae4421a05400677fb874e72fc949b28112597340468802ec` |
| collision | `0.0397097359` |
| w_spec / w_local | `0.8348 / 0.1652` |
| Stage3 hits / Recall@10 | **`2,512` / `0.10140481188438559`** |
| Recall@5 | `0.08283545938963345` |
| vs #501 / #579 / #584 | `+61 / −98 / −87` |
| vs R2 163 / R2 123 | `−38 / −54` |
| Stage4 | `PASS` (`audit_20261203T205708Z`) |
| R2 | `r2:genrec/283/` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_327e82fc0f2f4c059aa7fd2b573b13f1` |
| SID SHA256 | `0153acd8e87d9c733f40e85e24f5e081a86f6534696ba8a0232d49b4f6c40dbe` |
| collision | `0.0792178996` |
| w_spec / w_local | `0.8521 / 0.1479` |
| Stage3 hits / Recall@10 | **`2,396` / `0.09672210560310028`** |
| Recall@5 | `0.07678023575004037` |
| vs #488 / #579 / #584 | `−72 / +30 / +50` |
| vs R2 163 / R2 123 | `−154 / −170` |
| Stage4 | `PASS` (`audit_20261203T211141Z`) |
| R2 | `r2:genrec/284/` |

## Implementation limitation (important)

The frozen VQ STE is `x_q = x + (x_q - x).detach()` and the residual stack
subtracts each quantized term.  For `sg[s2] + q3`, the local Huber loss has
**zero gradient to every codebook and to the encoder**; it trains `head_local`
only.  The dedicated `test_dual_head.py` records this actual behaviour.  The
issue's requested non-zero L3 codebook gradient cannot be achieved without
changing the frozen quantizer, so it is reported rather than silently patched.
The observed graphm3 +30 therefore comes from the extra readout/target, not
from L3 codebook learning.

## Hypotheses

| id | status | result |
|---|---|---|
| H1: dual target buildable from one calibration | `SUPPORTED` | both targets identity-bound |
| H2: local loss reaches L3 codebook/encoder | `REFUTED` | STE cancellation test |
| H3: dual head improves graphm3 | `SUPPORTED` (partial) | 2,396 vs 2,366; still fails gate |
| H4: dual head keeps gate A | `SUPPORTED` | 2,512 |

## Closing checks

1. Production code: dual target, prefix API, dual heads, trainer wiring.
2. Tests: m3 **53 passed**, wedge **46 passed / 1 skipped**; DDP smoke both.
3. Training: both Stage2 (1000 epochs, four ranks) and both Stage3 (150 epochs,
   four ranks, beam 20).
4. Infra boundary: `FROZEN`; baselines/tools/assets untouched.
5. Remaining task: none; gate B is a scientific failure.

No retry, seed, ablation, or reference retraining was performed.
