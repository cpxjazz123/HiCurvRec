# Issue #293 — VERDICT

## Mechanism

Per-item graphlet role on the 2018 training graph — triangle (7,852), wedge (2,030), chain (31),
isolated (9) — mapped to a constant role curvature (1.0 / 0.5 / 1e-3). The only change: the
last-level **Sinkhorn assignment cost** becomes the per-role asinh ball distance (closed-form
grouped; identical to the `r48k_geometry` reference within 1.2e-7). `ROLE_KAPPA=None` restores the
baseline cost bitwise. Sinkhorn rule, encoder, codebooks, contrast, temperature, budget, seed are
frozen.

## Evidence

| item | value |
|---|---|
| identity (off switch) | candidate `_indices` == baseline bitwise |
| closed form vs reference | max diff 1.2e-7 (tol 1e-5) |
| activation | role κ changes the cost matrix and the Sinkhorn indices; finite |
| role table | 9,922 items; κ map verified; counts triangle/wedge/chain/isolated = 7,852/2,030/31/9 |
| Stage2 | 1000 epochs; SID `6bc50007…`; collision **0.0461** (baseline 0.0462) |
| SID quality gate | quant error 0.0418 (band 0.035–0.100), effective rank 6.40 |
| Stage3 | 150 epochs, `test_final.json` |

## Paired comparison (2018 population, 24,772 rows)

| arm | R@10 | R@5 | NDCG@10 |
|---|---|---|---|
| baseline `TIGER_2018_beh_rq` | **0.1036** | 0.0827 | 0.0766 |
| role geometry (this issue) | **0.0807** | 0.0669 | 0.0613 |
| Δ | **−0.0229 (−22.1 %)** | −0.0158 | −0.0153 |

## Conclusions (implementation / activation / downstream)

* **Implementation**: correct (bitwise off switch; the closed form matches the reference distance).
* **Activation**: the role curvature does reshape the Sinkhorn cost and the assignment indices.
* **Downstream**: despite an essentially identical L3 collision rate (0.0461 vs 0.0462), Stage3
  recall drops 22.1 % — the partition keeps its *count* structure but loses the co-occurrence
  quality that drives next-item recall. The collision diagnostic is blind to this.

## Knowledge increment

* The graphlet-role geometric bias **does not help** when placed in the Sinkhorn cost on 2018;
  combined with #178/#291 (curvature in the contrast is negative), every lawful placement of the
  role/curvature signal tested so far is negative on 2018.
* The role split (79 % triangle, 20 % wedge, <1 % chain/isolated) is largely a degree correlate;
  the assignment distortion it induces damages the partition's behavioural coherence.
* SID collision is not a sufficient proxy for SID quality: identical collision, 22 % recall loss.

## Status

C1–C8 of the frozen list: C1 PASS, C2 PASS (identity), C3 PASS (accuracy), C4 PASS (activation),
C5 PASS (table), C6 measured (0.0807 vs 0.1036 — the mechanism is rejected; the adoption floor 0.065
is met but the paired baseline is not beaten), C7 recorded, C8 evidence complete. The issue closes
as a **negative scientific result** under the frozen contract.
