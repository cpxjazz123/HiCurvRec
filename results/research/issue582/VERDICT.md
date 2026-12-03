# Issue #582 verdict — CauchyRicciRQ

## Outcome

**Gate A: FAIL** at **2,472** hits (line 2,481).  Per the issue's execution order,
gate B was not run.

| gate | hits | line | delta | result |
|---|---:|---:|---:|---|
| A graphwedge | **2,472** | 2,481 | **−9** | **FAIL** |
| B graphm3 | not run | 2,468 | — | gated by A |

The bounded Cauchy positive kernel expands graphm3's contrast as designed
(`K_sph [1.062, 2.721]`) and preserves zero-curvature degeneration, but the
same larger positive contrast reduces graphwedge from #579's 2,610 to 2,472.
The mechanism fails the first gate, so the graphm3 question remains untested.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_3625fcede21a4004bac0caf9e8b6c562` |
| SID SHA256 | `cbbe3702d7f25bd30335f9908e6babdf6b1cab9ac31ebe1c71bf856b0a94da23` |
| collision | `0.0380971578` |
| alpha_+ / K_sph | `1.113617` / `[1.2437, 3.0286]` |
| Stage3 hits / Recall@10 | **`2,472` / `0.09979008558049411`** |
| Recall@5 | `0.08158404650411755` |
| vs #501 / #579 / #580 | `+21 / −138 / −96` |
| vs base_rq / R2 163 / R2 123 | `+379 / −78 / −94` |
| Stage4 | `PASS` (`audit_20261203T185905Z`) |
| R2 | `r2:genrec/276/` |

## Mechanism audit

- graphwedge: `beta_-=0.637429`, `alpha_+=1.113617`, `K_sph` up to `3.0286`,
  total kernel `[0.1931, 2.8293]`, diagonal 0.
- graphm3: `beta_-=0`, `alpha_+=1.025543`, `K_sph` `[1.0621, 2.7211]`,
  diagonal 0.  This target was built but not trained because gate A failed.
- The exact Cauchy formula, zero-curvature degeneracy and DDP smoke tests pass.

## Hypotheses

| id | status | result |
|---|---|---|
| H1: Cauchy expands m3 contrast and preserves zero curvature | `SUPPORTED` | target identity ranges |
| H2: stronger contrast improves m3 Stage3 | `UNTESTED` | gate B not run |
| H3: Cauchy keeps graphwedge ≥2,481 | `REFUTED` | 2,472 |

## Closing checks

1. Production code implemented: yes.
2. Tests: m3 **52 passed**, wedge **45 passed / 1 skipped**; DDP smoke both.
3. Training: Stage2 A completed; Stage3 A completed.  Gate B skipped by the
   issue's explicit ordering because A < 2,481.
4. Infra boundary: `FROZEN`; baselines/tools/assets untouched.
5. Remaining executable task under the issue order: none; A failed.

No retry, seed, ablation, or reference retraining was performed.
