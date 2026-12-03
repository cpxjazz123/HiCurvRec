# Issue #580 verdict — ZeroDiagRankRicciRQ

## Outcome

**Gate A: PASS** at **2,568** hits.  **Gate B: FAIL** at **2,362** hits.

| gate | hits | line | delta | result |
|---|---:|---:|---:|---|
| A graphwedge | **2,568** | 2,481 | **+87** | **PASS** |
| B graphm3 | **2,362** | 2,468 | **−106** | **FAIL** |

The efficiency gate behaves exactly as designed (`eta=1` on wedge, `eta=0` on
graphm3), and the zero-curvature graphm3 branch lands at 2,362 — only 4 below
#579 and 106 below the frozen #488 line.  The positive-curvature perturbation
is not the remaining gate-B cause.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_a89da2f9dbf54ec5b7262c1d4d18ba49` |
| SID SHA256 | `43e9bfa6635e6f26fd615e90be7612e994b629bd0d97ba74b357abd5db77086c` |
| collision | `0.0349727877` |
| eta / c_eff | `1.0` / full `c*` |
| Stage3 hits / Recall@10 | **`2,568` / `0.10366542870983368`** |
| Recall@5 | `0.08380429517196836` |
| vs #501 / #572 / #576 / #579 | `+117 / −5 / +37 / −42` |
| vs base_rq / R2 163 / R2 123 | `+475 / +18 / +2` |
| Stage4 | `PASS` (`audit_20261203T182151Z`) |
| R2 | `r2:genrec/273/` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_53202bff1d704256ac77416d59551b8d` |
| SID SHA256 | `188f0ac7dafc5b3fb8542b47bf180e8d5440fbfd9b25ed71f47f5f375e37367a` |
| collision | `0.0772021770` |
| eta / c_eff | `0.0` / `0` |
| Stage3 hits / Recall@10 | **`2,362` / `0.0953495882447925`** |
| Recall@5 | `0.07782980784756983` |
| vs #488 / #572 / #576 / #579 | `−106 / +75 / −5 / −4` |
| vs base_rq / R2 163 / R2 123 | `+269 / −188 / −204` |
| Stage4 | `PASS` (`audit_20261203T183343Z`) |
| R2 | `r2:genrec/274/` |

## Mechanism audit

- graphwedge: `g_rank=0.454021`, `g_dist=0.405094`, `eta=1.0`; target top is
  `1.471474, 0.788347, ...`; full kernel retained.
- graphm3: `g_rank=0`, `eta=0`; target is the explicit-zero Euclidean spectrum
  `1.482250, 1.256015, 1.25, ...`; kernel is exactly the motif adjacency.
- The wedge target differs from #579 only by the canonicalization step
  (`g.sum_duplicates()`); that is enough to move Stage3 by −42 hits.
- The zero-curvature graphm3 branch is 2362, so the residual 106-hit gap is not
  caused by positive curvature.

## Hypotheses

| id | status | result |
|---|---|---|
| H1: wedge eta=1 | `SUPPORTED` | `0.454021/0.405094 -> 1.0` |
| H2: graphm3 eta=0 | `SUPPORTED` | `g_rank=0`; zero-curvature target |
| H3: efficiency gating recovers gate B | `REFUTED` | 2,362 < 2,468 |
| H4: efficiency gating keeps gate A | `SUPPORTED` | 2,568 ≥ 2,481 |

## Closing checks

1. Production code implemented: yes; efficiency gate, canonical zero diagonal,
   target wiring.
2. Tests run: m3 **55 passed**, wedge **48 passed / 1 skipped**; DDP smoke both.
3. Training completed: both Stage2 (1000 epochs, four ranks) and both Stage3
   (150 epochs, four ranks, beam 20).
4. Infra boundary: `FROZEN`; baselines/`tools`/`assets` untouched.
5. Remaining executable task: none; gate B is a scientific failure.

No retry, seed, ablation, or reference retraining was performed.
