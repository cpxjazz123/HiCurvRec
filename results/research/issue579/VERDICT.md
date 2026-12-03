# Issue #579 verdict — RicciSignedKernelRQ v3

## Outcome

**Gate A: PASS** at **2,610** hits.  **Gate B: FAIL** at **2,366** hits.

| gate | hits | line | delta | result |
|---|---:|---:|---:|---|
| A graphwedge | **2,610** | 2,481 | **+129** | **PASS** |
| B graphm3 | **2,366** | 2,468 | **−102** | **FAIL** |

The explicit zero-diagonal repair is real (the real graphm3 matrix had 7,841
non-zero diagonal entries after `GC.diffusion_matrix`), but it does **not**
recover the #488 spectrum exactly and does not recover gate B.  It does improve
graphwedge strongly and leaves graphm3 statistically where #576 left it
(−1 hit).

## Defect verification

- Synthetic K3: diagonal `0.0`; top singular `1.250000`, not `1.500000`.
- Real graphm3: `GC.diffusion_matrix` diagonal max `0.25`, 7,841 non-zero
  entries; `g.has_canonical_format == False`.  Explicit subtraction leaves
  diagonal `0.0` and top-5
  `1.482250, 1.256015, 1.250000, 1.250000, 1.250000`.
- `#488` archived top-5 is
  `1.486512, 1.256488, 1.250000, 1.250000, 1.250000`; max difference
  `0.00426`.  The repaired spectrum is close, not identical.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_8926de762d48411b8328da35fb27f91a` |
| SID SHA256 | `7877e9123e13802f67ae58e81651499a4587b166402ffe137072b107ff0db098` |
| collision | `0.0365853659` |
| Stage3 hits / Recall@10 | **`2,610` / `0.10536089132891975`** |
| Recall@5 | `0.08416760859034393` |
| vs #501 / #572 / #576 | `+159 / +37 / +79` |
| vs base_rq / R2 163 / R2 123 | `+517 / +60 / +44` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/270/` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_ab49e0c310c44dd18ba417295c6de440` |
| SID SHA256 | `87b70ba6cbe9e81613e7fb058644d1935ea8a9ce23d750abd61f8cf5404513c6` |
| collision | `0.0780084660` |
| Stage3 hits / Recall@10 | **`2,366` / `0.09551106087518166`** |
| Recall@5 | `0.07867753915711287` |
| vs #488 / #572 / #576 | `−102 / +79 / −1` |
| vs base_rq / R2 163 / R2 123 | `+273 / −184 / −200` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/271/` |

## Hypotheses

| id | status | result |
|---|---|---|
| H1: SciPy 1.13.1 `setdiag` fails on non-canonical CSR | `SUPPORTED` | real diagonal max `0.25`, 7,841 entries; explicit subtraction zeroes it |
| H2: explicit zeroing exactly reproduces #488 | `REFUTED` | top diff `0.00426`; #488 is not the repaired spectrum |
| H3: the repair recovers gate B | `REFUTED` | 2,366 < 2,468; −102 |
| H4: the repair keeps gate A | `SUPPORTED` | 2,610 ≥ 2,481; +129 |

## Closing checks

1. Production code implemented: yes; explicit zero-diagonal helper and target
   wiring in both candidates.
2. Tests run: m3 **52 passed**, wedge **45 passed / 1 skipped**; DDP smoke both.
3. Required training completed: both Stage2 (1000 epochs, four ranks) and both
   Stage3 (150 epochs, four ranks, beam 20).
4. Infra boundary: `FROZEN`; baselines, `tools/`, `assets/` untouched.
5. Remaining executable task: none within the issue; gate B is a scientific
   failure, not an implementation failure.

No retry, seed, ablation, or reference retraining was performed.
