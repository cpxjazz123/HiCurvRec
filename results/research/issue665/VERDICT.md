# Issue #665 verdict — directed-FFL v2 migration

## Acceptance checklist

| ID | Requirement | Actual | Evidence | Verdict |
|---|---|---|---|---|
| C1 | Copy FFL baseline; v2 math unchanged; `model/*.py` byte-identical | candidate tree; six added mechanism/test files; model byte-identical | `PROVENANCE.json` | **PASS** |
| C2 | β=0 target arrays equal `graphffl.build_arrays` | all six arrays + `content_digest` equal | `logs/build_target.log`; `tests/test_target_equivalence.py` | **PASS** |
| C3 | Unit suite: φ=0, φ>0 damping, self-loop, audit bounds, β=0, gradcheck, DDP | 54 passed; 5 v2 mutations detected; DDP 4-rank PASS | `logs/pytest_all.log`, `logs/pytest_mutation.log`, `logs/ddp_smoke.log` | **PASS** |
| C4 | End-to-end zero-curvature equivalence on real graph | `zero_curve_all_equal=true` | `logs/build_target.log` | **PASS** |
| C5 | Stage2 frozen recipe | 4 ranks, 1000 epochs, seed 42, global batch 4096, 49 s | `completion_receipt.json` | **PASS** |
| C6 | SID export, collision, occupancy, layer metrics, admission | SID `a9ff36aa…`; collision `0.07438`; admission allow | `stage2_metrics/a9ff36aa….json`; `stage3_start` response | **PASS** |
| C7 | Stage3 frozen protocol with same-run trace | generation `Dec-05-2026_21-09-24`; 150 epochs, beam 20; 4 trace shards; 24,772 predictions | `test_final.json`, `decode_trace.npz` | **PASS** |
| C8 | Stage4 PASS; R2 six pieces | `PASS`, `archive_ready=true`, `issues=[]`; `r2:genrec/357/` | `audit_20261205T101920Z.json`, ledger 357 | **PASS** |
| C9 | Full comparison table, paired diffs, first-loss, conditionals | reported vs 7 references | `REPORT.md`, `stage3_analysis.json` | **PASS** |
| C10 | Actual FFL branch and equivalence conclusion | `beta_plus=0.1191657`, `beta_minus=0`, kernel mean `1.0589368`; equivalence PASS | `graphffl_overlapdamp_v2_identity.json` | **PASS** |
| C11 | Decision ≥2,304 / >2,304 / <2,304 | **2,253 < 2,304**, negative recorded | `REPORT.md` | **PASS** (negative result) |
| C12 | Stage-two two-motif summary | m4 +98; FFL −51; m3 −167 | `REPORT.md` | **PASS** |

## Result

**Official:** 2,253 / 24,772 (`R@10=0.0909494591`), vs frozen FFL #498 2,304 → **−51 hits (−0.2059 pp)**. Stage4 PASS; R2 `r2:genrec/357/`.

A first generation `Dec-05-2026_20-53-14` (2,141 hits) used the stale frozen trainer and lacks the required trace shards; it is **rejected for archive/verdict**. The official trace-complete run is `Dec-05-2026_21-09-24`. Both runs are below 2,304; the 112-hit spread is recorded as a reproducibility limit, not used to select a favourable seed.

## Hypotheses

| ID | Status | Reason |
|---|---|---|
| H1 (motif-dependent) | **SUPPORTED** | FFL 2,253 < 2,304; m3 also negative; m4 positive. |
| H2 (universal gain) | **REFUTED** | FFL does not exceed its baseline; no universal effect. |
| H3 (β=0 equivalence) | **RESOLVED** | All target arrays and digest equal `graphffl.build_arrays`. |
| H4 (attribution) | **SUPPORTED** | Target hash/identity, source snapshot, SID, and trace all bind one run; no target-builder drift. |

## Closing checks

1. Production code implemented: **yes**.
2. Necessary tests actually executed: **yes** (54 tests, 5 mutations, grad, DDP, Stage2 smoke).
3. Required training completed: **yes** (Stage2 `stage2_bb8019d7…`, official Stage3 `Dec-05-2026_21-09-24`).
4. Infra boundary respected: **yes** (FROZEN; no public Infra/asset modifications).
5. Any executable unfinished task: **no** (negative result is the issue-defined terminal outcome).

## Knowledge increment

The v2 kernel is **not** a universal cross-motif gain. It improves m4 (+98) but degrades m3 (−167) and FFL (−51). The next stage-two decision should treat motif geometry as the moderating variable, not apply v2 uniformly.
