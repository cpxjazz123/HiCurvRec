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

## Gate-B target confound

The zero-gate graphm3 target is **exactly** the current graphm3 Euclidean target,
not the archived #488 file:

| target | sha256 | interpreter / SciPy | top raw norms |
|---|---|---|---|
| `issue488/motif_tri_coords.npz` | `25cc820c…` | Python 3.10.20 / SciPy 1.15.3 | `1.4865, 1.2565, 1.2500, …` |
| `issue574/graphm3_rankricci_coords.npz` | `1030b53f…` | Python 3.9.25 / SciPy 1.13.1 | `1.5000, 1.5000, 1.5000, …` |

With `g_rank=0`, `kernel_adjacency` returns the triangle adjacency `a.copy()`
with all weights `1.0`, and `graphcoord.diffusion_matrix(a)` equals
`graphm3.motif_matrix(graph)` exactly; rebuilding `graphm3.build_arrays(graph)`
under the Stage2 interpreter reproduces the #574 target byte-for-byte
(max abs diff `0.0`). The #488 file was built with the Stage1/3 interpreter and
is **not reproducible under the Stage2 interpreter**; its top singular values
are not the true top spectrum (`eigsh` gives `1.500012, 1.500002, 1.499964, …`).
#572's independent graphm3 run used the same Stage2-interpreter target and
scored `2,287`; #574 scores `2,285` (`−2`). The `−183` against the frozen #488
line is therefore dominated by the target/interpreter drift, not by the rank
gate. The frozen acceptance rule still judges gate B as FAIL; no reference
retraining was performed.

## Conclusion

The rank gate does what it says for graphwedge: it activates 90.8% of the
curvature and passes gate A. It collapses graphm3 to zero curvature and
reproduces #572's Euclidean rebuild within 2 hits, but that rebuild is still 183
hits below the archived #488 target. Thus the proposed rank-gated route does not
provide a cross-motif pass under the frozen gate-B line. No retry, seed,
ablation, or reference retraining was performed.
