# Issue #495 diagnosis

## Observation

Route A (#488, pure triangle motif) is the strongest of the three completed
routes and the only one that beats `base_rq` by more than one percentage point,
but it loses 82 hits against R2 163.  Its measured weakness is coverage:

| candidate | motif | valid nodes | R@10 | vs base_rq | vs R2 163 |
|---|---|---:|---:|---:|---:|
| #488 `graphm3` | `A_△` | 7,852 (79.14%) | 0.099629 | +375 | −82 |
| #489 `graphhier` | `A_△` L1 + `A_□` L2 | 7,852 / 9,755 | 0.096238 | +291 | −166 |
| #490 `graphgate` | gated diffusion | 9,913 | 0.097651 | +326 | −131 |

`A_□` alone was never trained through the baseline readout; #489 exposed it only
through a second head at rank 16 and a 0.01 weight.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H22 | Coverage is the binding constraint: a 98.32% motif beats the 79.14% motif at equal everything else. | #488 coverage 79.14%, #489 measured 98.32% for `A_□` | UNTESTED |
| H23 | The 4-ring signal is noisier than the triangle signal, so extra coverage does not help recall. | #489's L2 head achieved only 0.096 overall | UNTESTED |
| H24 | The −82 gap of #488 is caused by L3 conditional survival (0.736 vs 0.761), not by L1/L2. | `results/research/issue488/stage3_analysis.json` | SUPPORTED (observational) |
| H25 | Any single-motif spectral target saturates below the plain diffusion coordinate. | #488/#489 both below R2 163 | INCONCLUSIVE |

## Root-cause evidence used

- `results/research/issue488/stage3_analysis.json`: first failures
  12,271/8,104/1,161/768; conditional L2|L1 0.3517, L3|L2 0.7360.
- `results/research/issue489/graphhier_stats.json`: `A_□` valid 9,755 /
  masked 167 / 398,562 pairs.
- `results/research/issue490/stage3_analysis.json`: gating route nets −131.

## Six pre-training answers

1. **Specific problem**: is #488's shortfall driven by its 20.86% masked
   catalogue, or by the motif family?
2. **Evidence**: #488 is the best route but loses 82 hits; #489 measured `A_□`
   coverage at 98.32%.
3. **Mechanism action**: identical readout/ramp/rank to #488, target swapped to
   `A_□`; nothing else changes.
4. **Substantive difference**: same gradient destination and same loss as #488,
   only the target array differs — a clean single-variable comparison.
5. **Resolution metric**: `test_R@10` paired against `base_rq`, `graphm3`
   (0.09962861295010496), R2 163 and R2 123, plus the layered decomposition.
6. **Knowledge if negative**: isolates "coverage" from "motif family" and shows
   whether the triangle advantage is a topology effect or a mask artefact.
