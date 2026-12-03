# Issue #584 verdict — MyersHeatRicciRQ

## Outcome

**Gate A: PASS** at **2,599** hits.  **Gate B: FAIL** at **2,346** hits.

| gate | hits | line | delta | result |
|---|---:|---:|---:|---|
| A graphwedge | **2,599** | 2,481 | **+118** | **PASS** |
| B graphm3 | **2,346** | 2,468 | **−122** | **FAIL** |

The heat operator is exact and kappa=0 makes wedge bit-identical to #579, but
the higher-order m3 diffusion **reduces** Stage3 by 16 hits relative to the
zero-curvature branch.  Slow mixing is not the missing factor.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_4291aa206186460b95f2cf2ba97a5000` |
| SID SHA256 | `ba2922e162e9a6b65f6459a6c052ac5dc330965ece67bc11c23e8a964c03800e` |
| collision | `0.0351743600` |
| kappa | `0.0` |
| Stage3 hits / Recall@10 | **`2,599` / `0.10491684159534959`** |
| vs #501 / #579 / #580 / #582 | `+148 / −11 / +31 / +127` |
| vs R2 163 / R2 123 | `+49 / +33` |
| Stage4 | `PASS` (`audit_20261203T192611Z`) |
| R2 | `r2:genrec/277/` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_21b254ced48f4af2b37d9d7759b70cdf` |
| SID SHA256 | `dd68817f5aa9f7a672b8436d872d0d27c4dc19a86aaf33362b2e6bfd79c1d480` |
| collision | `0.0812336223` |
| kappa | `0.3813362122` |
| target top | `1.770883, 1.452636, 1.452583, …` |
| Stage3 hits / Recall@10 | **`2,346` / `0.0947036977232359`** |
| vs #488 / #579 / #580 | `−122 / −20 / −16` |
| vs R2 163 / R2 123 | `−204 / −220` |
| Stage4 | `PASS` (`audit_20261203T194104Z`) |
| R2 | `r2:genrec/279/` |

## Hypotheses

| id | status | result |
|---|---|---|
| H1: wedge kappa=0 equals #579 | `SUPPORTED` | target sha `c41e1cd7…` |
| H2: heat changes m3 spectrum | `SUPPORTED` | top `1.770883…`; diagonal 0 |
| H3: heat improves m3 | `REFUTED` | 2,346 < 2,362 |
| H4: heat keeps gate A | `SUPPORTED` | 2,599 |

## Closing checks

1. Production code implemented: matrix-free heat operator, target wiring.
2. Tests: m3 **55 passed**, wedge **48 passed / 1 skipped**; dense heat
   equivalence `<1e-12`; DDP smoke both.
3. Training: both Stage2 (1000 epochs, four ranks) and both Stage3 (150 epochs,
   four ranks, beam 20).
4. Infra boundary: `FROZEN`; baselines/tools/assets untouched.
5. Remaining task: none; gate B is a scientific failure.

No retry, seed, ablation, or reference retraining was performed.
