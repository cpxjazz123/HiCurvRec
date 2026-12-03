# Issue #587 verdict — IsoSpecRicciRQ v2

## Outcome

**Gate A: FAIL** at **2,411** hits (line 2,481).  Per the issue's execution
order, gate B was not run.

| gate | hits | line | delta | result |
|---|---:|---:|---:|---|
| A graphwedge | **2,411** | 2,481 | **−70** | **FAIL** |
| B graphm3 | not run | 2,468 | — | gated by A |

The missing `/RANK` is confirmed and the repair improves #586 by **+71** hits
and lowers collision from `0.0855` to `0.0442`.  It still does not recover
gate A or the #579 level.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_dd85285d615442d99508aadcfa775964` |
| SID SHA256 | `8e6c42b8069a8c5fa8d9fa98c6eb50e3b0cd264a4bb9139c587cc07943ddf723` |
| collision | `0.0442451119` |
| s_iso | `0.0049658870` |
| mean column variance | `1.0` |
| Stage3 hits / Recall@10 | **`2,411` / `0.09732762796705959`** |
| Recall@5 | `0.0788793799450993` |
| vs #586 / #501 / #579 | `+71 / −40 / −199` |
| vs R2 163 / R2 123 | `−139 / −155` |
| Stage4 | `PASS` (`audit_20261203T203051Z`) |
| R2 | `r2:genrec/282/` |

## Mechanism audit

- `s_iso` repaired from `0.0280913` to `0.0049659`; mean column variance is
  `1.0`, element mean square `1.0`, row mean square `32.0`.
- Collision improves from `0.08547` to `0.04425`; the remaining gap to #579
  (`0.03659`) persists.
- The graphm3 v2 target was built (`s_iso=0.0113325`, mean column variance
  `1.0`) and unit-tested but not trained because gate A failed.

## Hypotheses

| id | status | result |
|---|---|---|
| H1: missing 1/RANK causes the #586 collapse | `SUPPORTED` | collision and hits improve |
| H2: the repair recovers gate A | `REFUTED` | 2,411 < 2,481 |
| H3: the repair recovers #579 | `REFUTED` | −199 |

## Closing checks

1. Production code implemented: yes.
2. Tests: m3 **54 passed**, wedge **47 passed / 1 skipped**; DDP smoke both.
3. Training: Stage2 A and Stage3 A completed; B skipped by the issue order.
4. Infra boundary: `FROZEN`; baselines/tools/assets untouched.
5. Remaining task: none under the issue order.

No retry, seed, ablation, or reference retraining was performed.
