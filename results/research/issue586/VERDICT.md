# Issue #586 verdict — IsoSpecRicciRQ

## Outcome

**Gate A: FAIL** at **2,340** hits (line 2,481).  Per the issue's execution
order, gate B was not run.

| gate | hits | line | delta | result |
|---|---:|---:|---:|---|
| A graphwedge | **2,340** | 2,481 | **−141** | **FAIL** |
| B graphm3 | not run | 2,468 | — | gated by A |

The isotropic standardization preserves the spectrum exactly but damages the
Stage2/Stage3 pipeline: wedge collision rises from `0.0366` to `0.0855`, and
recall falls from #579's 2,610 to 2,340.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_62c99410b95743ec811403292d505f2b` |
| SID SHA256 | `c2d6a81a0ebff189cc9127c97429527ddd3bec24fed37a35fe733bc348cb270d` |
| collision | `0.0854666398` |
| s_iso | `0.0280912987` |
| Stage3 hits / Recall@10 | **`2,340` / `0.09446148877765219`** |
| Recall@5 | `0.07770870337477798` |
| vs #501 / #579 / #580 / #584 | `−111 / −270 / −228 / −259` |
| vs R2 163 / R2 123 | `−210 / −226` |
| Stage4 | `PASS` (`audit_20261203T200542Z`) |
| R2 | `r2:genrec/280/` |

## Mechanism audit

- `sd_min == sd_max == s_iso` for both targets; global RMS of valid coords is
  `1.0`; distance ratio is exactly `1/s_iso` in tests.
- Column variances are no longer equal (`0.01745–0.11268` on wedge); the
  singular-value magnitude is retained by construction.
- The m3 target was built (`s_iso=0.064106`, top `1.48436, 1.25681, ...`,
  diagonal 0) and unit-tested, but not trained because gate A failed.

## Hypotheses

| id | status | result |
|---|---|---|
| H1: isotropic normalization preserves spectrum | `SUPPORTED` | sd equal; unit RMS |
| H2: it changes Stage2 geometry | `SUPPORTED` | collision 0.0855 vs 0.0366 |
| H3: it keeps gate A | `REFUTED` | 2,340 < 2,481 |
| H4: it improves graphm3 | `UNTESTED` | gate B not run |

## Closing checks

1. Production code implemented: yes.
2. Tests: m3 **54 passed**, wedge **47 passed / 1 skipped**; DDP smoke both.
3. Training: Stage2 A and Stage3 A completed; B skipped by the issue order.
4. Infra boundary: `FROZEN`; baselines/tools/assets untouched.
5. Remaining task: none under the issue order.

No retry, seed, ablation, or reference retraining was performed.
