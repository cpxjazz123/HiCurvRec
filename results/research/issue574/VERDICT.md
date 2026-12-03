# Issue #574 verdict — RankGatedRicciRQ

## Outcome

- **Gate A (graphwedge): PASS** at **2,489** hits (line 2,481).
- **Gate B (graphm3): FAIL** at **2,285** hits (line 2,468, delta −183).

The ranking gate is active: graphwedge `g_rank=0.4540206585` activates
`c_eff = 0.9080413171 c*`; graphm3 `g_rank=0` sets `c_eff=0` and both kernel
gates to zero.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_611d1f679a0f46e294f029582e8ebf74` |
| SID SHA256 | `a58a5ef44cad86654dbf5f1393ef6a8a58ac0e76fe2a3983c20b80f440aed99d` |
| collision | `0.0337633542` |
| Stage3 hits / Recall@10 | **`2,489` / `0.1004763443`** |
| Recall@5 | `0.0804133699` |
| vs #501 / #572 / #567 | `+38 / −84 / −11` |
| vs base_rq / R2 163 / R2 123 | `+396 / −61 / −77` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/264/` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_ba69cb79eb0d4067934be86243f4e1fa` |
| SID SHA256 | `d8df17312dc97c1268a92744643d23d9d626f988413cf54bc99a499a8e72f158` |
| collision | `0.0766982463` |
| Stage3 hits / Recall@10 | **`2,285` / `0.0922412401`** |
| Recall@5 | `0.0753269821` |
| vs #488 / #570 / #572 | `−183 / +112 / −2` |
| vs base_rq / R2 163 / R2 123 | `+192 / −265 / −281` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/265/` |

## Conclusion

The rank gate does what it says for graphwedge: it activates 90.8% of the
curvature and passes gate A. It collapses graphm3 to zero curvature, but the
result is still 183 hits below #488. Thus the proposed rank-gated route does not
yet provide a cross-motif pass. No retry, seed, ablation, or reference
retraining was performed.
