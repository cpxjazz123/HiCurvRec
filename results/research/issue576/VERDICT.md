# Issue #576 verdict — DeflatedRicciRQ

## Outcome

**Gate A: PASS** at **2,531** hits.  **Gate B: FAIL** at **2,367** hits.

| gate | hits | line | delta | result |
|---|---:|---:|---:|---|
| A graphwedge | **2,531** | 2,481 | **+50** | **PASS** |
| B graphm3 | **2,367** | 2,468 | **−101** | **FAIL** |

The deflated target improves graphm3 by **+80** vs #572 (`2,287`) and **+82** vs
#574 (`2,285`), but it cannot reach the archived #488 line.  The issue's claim
of 32 trivial `1.5` modes is not supported: graphm3 has four leading
stationary/near-stationary modes (`1.5000 ×3`, `1.4975`), and the `#488` target
is a different SciPy result (see `DIAGNOSIS.md`).

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_76bad317dff74179930724b16e8a149c` |
| SID SHA256 | `d5d30596b045d30c18679bf6ac48f10d7a1ab5845008bd1a90b2dbf2cee904fe` |
| collision | `0.0366861520` |
| Stage3 hits / Recall@10 | **`2,531` / `0.10217180687873405`** |
| Recall@5 | `0.08097852414015824` |
| vs #501 / #572 / #574 | `+80 / −42 / +42` |
| vs base_rq / R2 163 / R2 123 | `+438 / −19 / −35` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/267/` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_8b30be54c3a44b369928b789ea785841` |
| SID SHA256 | `2bd6816a7052555507729ae015b2b8e08d234b5c51a7893ab6a84f3b7e948211` |
| collision | `0.0884902237` |
| Stage3 hits / Recall@10 | **`2,367` / `0.09555142903277894`** |
| Recall@5 | `0.07750686258679154` |
| vs #488 / #572 / #574 | `−101 / +80 / +82` |
| vs base_rq / R2 163 / R2 123 | `+274 / −183 / −199` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/268/` |

## Mechanism audit

- graphwedge: one stationary mode removed; plain top-4 `1.477374, 0.797451,
  0.767522, 0.720651` -> deflated `0.796539, 0.766340, 0.719565, 0.640672`.
- graphm3: four modes removed; plain top-4 `1.500000, 1.500000, 1.500000,
  1.497541` -> deflated `1.351403, 1.333120, 1.298026, 1.274953`.
- projector orthogonality `2.1e-16` (wedge), `6.2e-17` (m3); the deflation
  operator is exactly symmetric in tests.
- The archived #488 target top is `1.4865, 1.2565, 1.2500, ...`; deflation does
  not reproduce it (max difference `0.1418` on the diagnostic spectrum).
  Therefore the gate-B shortfall is not evidence that the Ricci kernel is wrong;
  it is the combination of a different target and the giant component's
  principal-mode removal.

## Hypotheses

| id | status | result |
|---|---|---|
| H1: 32 trivial modes cause the collapse | `REFUTED` | only four leading stationary/near-stationary modes exist |
| H2: #488 target is a SciPy/interpreter artifact | `SUPPORTED` | Stage2 rebuild digest differs; `eigsh` true spectrum |
| H3: deflation reproduces #488 | `REFUTED` | deflated top starts at `1.3514`, not `1.4865` |
| H4: deflation improves graphm3 even without exact #488 match | `SUPPORTED` | 2,367 vs 2,287 (#572) / 2,285 (#574) |
| H5: full Ricci + one-mode deflation keeps graphwedge ≥ 2,481 | `SUPPORTED` | 2,531 |

## Closing checks

1. Production code implemented: yes (two candidate trees, target wiring,
   deflation module, trainer).
2. Tests actually run: yes, 54 m3 + 48 wedge passed; DDP smoke both.
3. Required training completed: yes, both Stage2 runs (1000 epochs, four ranks)
   and both Stage3 runs (150 epochs, four ranks, beam 20).
4. Infra boundary: `FROZEN`; public `tools/`, `assets/`, Stage3 trainer and
   baselines unchanged.  The only target-identity metadata correction was in
   the candidate sidecar and the Stage2 metrics record; no retraining.
5. Remaining executable task: none within the issue; gate B is a scientific
   failure, not an implementation failure.

No retry, seed, ablation, or reference retraining was performed.
