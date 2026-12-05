# Issue #673 — read / freeze

- Issue: `#673` — graphm3 expert: SimplicialCurvDiffusionRQ, target `S(m3)=2,397`.
- Issue body sha256: `9ab608d068c3eeee53ce6ab7cafcaf15263c72216ad25c16ac62f8815acd2501`
- Captured body: `results/research/issue673/ISSUE.md`
- `INFRA_MODE = FROZEN`: the issue authorizes a new research mechanism and its dedicated tests only; no public Infra/asset/Stage3 entry change.
- Training needed? **Yes** — the decision is Stage3 `test_R@10` on a new Stage2 SID.

## Frozen acceptance checklist

| ID | Criterion | Threshold | Data / output | Oracle |
|---|---|---|---|---|
| C1 | Copy from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; `model/*.py` byte-identical; register SHAs and mechanism diff | exact | new tree `stage2_RQ-VAE/TIGER_2018_graphm3_simplicialcurv_rq` | `PROVENANCE.json` |
| C2 | λ=0 end-to-end equality with `graphm3.build_arrays` | exact 0 error | `raw/coords/mu/sd/valid/item_ids/content_digest` | `build_target.py` |
| C3 | Face channel: symmetric, non-negative, no self-loop; `H` matches triangle enumeration | exact | tests | pytest logs |
| C4 | Curvature weights bounded; `κ_σ` finite; zero-face/zero-weight degeneracy | exact | tests | pytest logs |
| C5 | Same-degree topology distinguishes face channel; gradient path; 4-rank DDP smoke | PASS | tests, `grad_check.py`, `ddp_smoke.py` | logs |
| C6 | Numerical stability: finite SVD, norm clipping | PASS | identity JSON, tests | logs |
| C7 | Stage2 frozen recipe: 4 ranks, 1024/rank, grad-accum 1, global 4096, 1000 epochs, seed 42, KMeans 42 | exact | `stage2_start` run | run logs |
| C8 | SID export, collision, occupancy, P/N/C, `l1_hard_er`, entropy, λ, triangle count, `w_T` quantiles, face share, spectral difference, target deviation | recorded; admission allow | SID + metrics | recompute/gates |
| C9 | Stage3 frozen: 150 epochs, seed 42, beam 20, same-run trace; predictions/meta | exact | Stage3 generation | `test_final.json`, trace |
| C10 | Stage4 PASS, archive_ready, issues=[]; R2 six pieces | PASS | audit + ledger | `stage4_audit` |
| C11 | Report Recall@10 vs 2,367/2,397/#488 2,468/base_rq 2,093/R2 163 2,550/R2 123 2,566, paired and row swaps; first-loss; conditionals; ER; zero-hit shares | all reported | `REPORT.md` | analysis |
| C12 | Decision: ≥2,397 pass; <2,397 record failure and iterate another m3 expert, not another motif | issue text | `VERDICT.md` | evidence table |

## Candidate modification scope

- New tree only: `simplicial_m3.py`, target/identity, trainer import/path/mechanism strings, mechanism-specific tests.
- No modification of `tools/`, `assets/` binaries, frozen baseline, Stage3 entry, public evaluators/archivers, Skill/CLAUDE.md.

## Verification plan

| unit | action | reason |
|---|---|---|
| λ=0 target equivalence | RUN | new target builder |
| face channel / curvature / degeneracy / topology / gradient / DDP | RUN | new mechanism |
| FFL/m3 baseline tests | RUN | copied tree + new target |
| real-entry spend | RUN | admission |
| Stage2/Stage3/Stage4/R2 | RUN | issue requires new SID and recall |

## Infra snapshot

`results/research/issue673/infra_snapshot_1.json`; checkpoint 3 is identical.

## Execution

### Target and tests
- m3 2-simplex target; λ `0.4290848290`, faces `204,756`.
- λ=0 arrays/digest equal `graphm3.build_arrays`.
- 54 tests pass; 5 mutations; grad_check PASS; DDP PASS.

### Stage2
- `stage2_a13ee202ab724effbfae024526250d29`, 1000 epochs, 4 ranks, 49 s.
- Collision `0.0291272`; SID `b16e83f2…`; layer `l3_collision 0.0287240`.

### Stage3
- Generation `Dec-05-2026_23-58-10`: **2,281 / 24,772**, `R@10 0.0920797675`.
- Stage4 PASS (`audit_20261205T130818Z`), R2 `r2:genrec/359/`.
- Decision: `< 2,397`, negative; next m3 expert required, no other motif.
