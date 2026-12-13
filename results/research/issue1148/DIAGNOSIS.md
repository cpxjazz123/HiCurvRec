# Issue #1148 diagnosis - isolate L1, then shape the residual

## Phenomenon

Historical Stage-2 curvature variants v51b-v58 all lost L1; the archived
`fullDelta/L1Delta` mean is 0.1514. The only repeatable gain was `L3|L2`.
A shared readout target changes L1 even when the intended object is late.

## Competing hypotheses

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | Curvature and L1 compete through a shared readout/target. | v51b-v58 slope 0.1514; v58 full 1,708 vs 2,136. | SUPPORTED |
| H2 | Freezing Phase-1 L1 and reading only `r=z-q1` removes the L1 gradient. | 8 tests: frozen grads None; L1 codebook grad None; L1 SID equality 9,922/9,922. | SUPPORTED |
| H3 | The corrected per-item shape target is inert. | delta max 0.83123; beta-zero 220/235=93.62% (<95%); active items 1,580. | REFUTED |
| H4 | The shape readout improves future `L2|L1`/`full`. | No training authorized. | UNTESTED |

## Six pre-training questions

1. **Problem**: prior curvature variants damage L1 while aiming at late codes.
2. **Evidence**: v51b-v58 slope mean 0.1514; v58 full 1,708 vs Phase 1 2,136.
3. **Mechanism**: frozen L1 + residual-only readout; curvature cannot reach L1.
4. **Difference**: no shared L1 target, no L1 codebook update, per-item
   `u_C(i)*r_i` instead of a component-constant vector, signed weights.
5. **Metric**: offline L1 equality/gradient isolation/zero-flow/non-inertness;
   future run: L1 displacement, `L2|L1`, `full`.
6. **If future run fails**: close the Stage-2 curvature channel; structural L1
   isolation is necessary but not sufficient.

## Offline measurements

- Graph: 9,922 nodes, 2,052 valid reciprocal nodes, 3,578 edges, 235 components.
- Signed-weight degree Spearman: **0.050931** (`|rho| <= 0.3` PASS).
- beta max 0.753464; zero components 220/235 (**93.617% < 95%** PASS).
- Active items 1,580 / 2,052 (76.998%); Delta norm max **0.831233** (>1e-6).
- `P0 Delta` max 8.77e-10; Laplacian row-sum max 1.71e-13.
- Phase-1 L1 SID equality: **true**, mismatches **0**.
