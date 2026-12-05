# Issue #645 verdict - round 2 (chain-first serial order)

## Implementation

`model/model.py` now routes the decoder input through `ChainThenRotation`:
value = cumulative hard Q, VJP = `J_rotation^T (J_chain^T g)`. The mechanism
tests pass: decoder value `decoder(Q)` matches to `1e-6`, the composite VJP
matches the independent chain-then-rotation reference (max abs 0), the
identity-rotation case returns exactly one chain gradient, and the fixed-weight
SID is identical to #632.

## Admission result

| item | value |
|---|---|
| Stage2 run | `stage2_4535da88e8b34abb91bed52ee0e2ecfa` |
| SID sha256 | `7f88713330b97bfcfe5dd969ef229a74c6ce30e011769dce9221502ce3592284` |
| levels [L1,L2,L3] | `[21, 43, 251]` |
| collision (exported SID) | **0.7103** (gate < 0.40) |
| trainer final_collision | 0.70994 |
| verdict | `GATE_REJECT`; no Stage3 |

## Diagnostics that led here

| variant | mirror / formal | outcome |
|---|---|---|
| issue round 1: rotation-first serial `J_chain^T (J_rotation^T g)` | 50-epoch mirror qr 1.0 -> 7.2, levels `[1,5,174]` | collapsed; not run formally |
| round 1 with unit scale | qr 1.0 -> 5.4, `[1,10,124]` | scale is not the sole driver |
| round 2: chain-first serial | 300-epoch mirror `[15,39,256]`; formal collision **0.7103** | GATE_REJECT |
| parallel minus identity (`J_rot^T g + J_chain^T g - g`) | 300-epoch mirror `[14,35,256]`, qr ~1.0 | rejected before formal |
| chain control (#630) | formal collision 0.292 | stable |
| #632 parallel hybrid | formal collision 0.3628, R2 344 | stable, R@10 0.0757 |

## Conclusion

Both legal serial orders (rotation-first per the issue text, and chain-first as
the first correction) collapse the L1/L2 occupancy; the unit-scale and
parallel-minus-identity variants do not rescue it. The only stable compositions
measured are the per-level chain alone and the #632 parallel sum. The issue's
serial premise is therefore rejected by the Stage2 gate. Per the issue text,
"坍缩及因此未通过准入不得作为关闭条件", the issue stays OPEN; the next
mechanism must address the stability of the rotation/chain interaction rather
than only the connection order.

## Closing checks (not closed)

The issue is not at a COMPLETED state: no non-collapsed Stage2 and no Stage3
readout. `PROGRESS.json` records the next hypothesis (stabilise the rotation
term before re-testing the connection), and the evidence above is the round-2
knowledge increment.
