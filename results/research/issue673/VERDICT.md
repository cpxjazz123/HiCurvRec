# Issue #673 verdict — m3 SimplicialCurvDiffusionRQ

## Acceptance checklist

| ID | Requirement | Actual | Evidence | Verdict |
|---|---|---|---|---|
| C1 | Copy m3 baseline; registry; model byte-identical | candidate tree; model hashes equal | `PROVENANCE.json` | **PASS** |
| C2 | λ=0 equals `graphm3.build_arrays` | all arrays + digest equal | `logs/build_target.log`, `tests/test_target_equivalence.py` | **PASS** |
| C3 | Face channel symmetric, non-negative, no self-loop; H matches triangles | K4/real checks pass | `tests/test_simplicial_m3.py` | **PASS** |
| C4 | `w_T` bounded, κ finite, zero-face degeneracy | pass | `tests/test_simplicial_m3.py` | **PASS** |
| C5 | Same-degree topology; gradient; 4-rank DDP | pass | tests, `logs/grad_check.log`, `logs/ddp_smoke.log` | **PASS** |
| C6 | Numerical stability | finite arrays; spectral diff recorded | identity | **PASS** |
| C7 | Stage2 frozen recipe | `stage2_a13ee202…`; 4 ranks, 1000 epochs, 49 s | completion receipt | **PASS** |
| C8 | SID, collision, occupancy, P/N/C, λ, faces, `w_T`, spectral diff, admission | SID `b16e83f2…`; collision `0.02872`; admission allow | `stage2_metrics/b16e83f2….json` | **PASS** |
| C9 | Stage3 frozen + same-run trace | `Dec-05-2026_23-58-10`; four shards; 24,772 rows | `test_final.json`, `decode_trace.npz` | **PASS** |
| C10 | Stage4 PASS; R2 six pieces | PASS, archive_ready, issues=[]; `r2:genrec/359/` | audit + ledger | **PASS** |
| C11 | Report vs 2,367/2,397/#488 2,468/base 2,093/R2 163/R2 123; paired, first-loss, conditionals, ER | reported | `REPORT.md`, `stage3_analysis.json` | **PASS** |
| C12 | Decision ≥2,397 pass; <2,397 record failure and continue m3 experts | **2,281 < 2,397**, failure recorded | `REPORT.md` | **PASS** (negative result) |

## Result

**2,281 / 24,772** (`R@10=0.0920797675`), vs S(m3)=2,397 → **−116**; vs baseline_ref 2,367 → −86; vs #488 single 2,468 → −187. Stage4 PASS; R2 `r2:genrec/359/`.

## Hypotheses

| ID | Status | Reason |
|---|---|---|
| H1 (face channel lifts m3 to ≥2,397) | **REFUTED** | 2,281 < 2,397. |
| H2 (face channel neutral/harmful) | **SUPPORTED** | −86 vs baseline_ref; −20 vs v2 m3. |
| H3 (λ=0 exact) | **RESOLVED** | Arrays and digest equal `graphm3.build_arrays`. |
| H4 (attribution) | **SUPPORTED** | Target/identity/SID/trace bind the official run; no target-builder drift. |

## Closing checks

1. Production code implemented: **yes** (`simplicial_m3.py`, trainer wiring, target).
2. Necessary tests executed: **yes** (54 tests, 5 mutations, grad check, DDP, Stage2 smoke).
3. Required training completed: **yes**.
4. Infra boundary respected: **yes** (FROZEN; no public Infra/asset modification).
5. Any executable unfinished task in this issue: **no**; the issue-defined terminal outcome is a negative expert result.

## Knowledge increment

The m3 gap is not caused by missing 2-simplex faces, at least not through this face-walk construction: adding 204,756 faces with λ=0.429 lowers recall. The next m3 expert must test a different structural hypothesis; do not move to another motif on this evidence.
