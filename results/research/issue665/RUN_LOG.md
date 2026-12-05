# Issue #665 — read / freeze

- Issue: `#665` — 【图结构监督迭代】阶段二跨模体普遍性验证（2/2）：将 #647 零缺陷 OverlapDampedCurvKernelRQ v2 零手改迁移至 graphffl
- Issue body sha256: `d2e8474477203a9a533a60d97fb4b0adf412fdf8cb05a625d3596cee744ba42c`
- Captured body: `results/research/issue665/ISSUE.md`
- `INFRA_MODE = FROZEN`: the issue authorizes only the motif-target migration; it does not authorize new or repaired public infrastructure.
- Training needed? **Yes** — the acceptance metric is Stage3 `test_R@10` on a new Stage2 SID, which can only be produced by new weights. See issue §2–§5.

## Frozen acceptance checklist

| ID | Criterion | Threshold | Data / output | Oracle |
|---|---|---|---|---|
| C1 | Copy from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`; v2 math unchanged; `model/*.py` byte-identical | exact | new tree `stage2_RQ-VAE/TIGER_2018_graphffl_overlapdamp_v2_rq`; `PROVENANCE.json` | per-file sha256 |
| C2 | β=0 target arrays equal `graphffl.build_arrays` | exact equality | `raw/coords/mu/sd/valid/item_ids/content_digest` | `build_target.py` |
| C3 | Unit suite: φ=0 equality, φ>0 strict damping, self-loop clearing, φ∈[0,1], real-kernel audit bounds, β=0 identity, geometry identity, same-degree topology, gradcheck, 4-rank DDP | all PASS | tree `tests/`, `scripts/` | pytest logs |
| C4 | End-to-end zero-curvature equivalence on the real graph | exact equality | `build_target.py` + identity | identity JSON |
| C5 | Stage2 frozen recipe: 4 ranks, 1024/rank, grad-accum 1, global batch 4096, 1000 epochs, seed 42, KMeans 42 | exact | `stage2_start` run | run logs / `stage2_status` |
| C6 | SID export, collision rate, occupancy, P/N/C, `l1_hard_er`, entropy, FFL β±, curvatures, φ quantiles, kernel stats | recorded; admission `allow` | `item_sids.json`, `stage2_metrics`, stage3 admission | recompute + stage3 gate |
| C7 | Stage3 frozen: 150 epochs, 4 ranks, seed 42, beam 20, same-run decode trace; predictions/meta | exact | Stage3 generation | `test_final.json`, trace |
| C8 | Stage4 audit PASS, archive_ready, issues=[]; R2 six pieces | PASS | audit JSON, R2 ledger | `stage4_audit` |
| C9 | Report same 24,772 rows: Recall@10 vs FFL base #498 (2,304), base_rq (2,093), R2 163 (2,550), R2 123 (2,566), #647 A (2,578), #648 m3 (2,301), #663 m4 (2,404); paired diffs and row swaps; L1/L2/L3/full first-loss; conditional L2|L1, L3|L2; ER; zero-hit shares | all reported | `REPORT.md`, `stage3_analysis.json` | replay/analysis |
| C10 | Report actual FFL mechanism branch values and zero-curvature equivalence conclusion | all reported | identity + report | identity JSON |
| C11 | Decision: ≥2,304 not worse; >2,304 positive; <2,304 honest negative | issue text | `VERDICT.md` | evidence table |
| C12 | Stage-two two-motif summary | required | `VERDICT.md` / `COMMENT_final.md` | text |

## Mechanism modification scope

- New candidate tree only: copied baseline, two mechanism modules (`curvdiff_ffl.py`, `riccikernel_ffl.py`), trainer import/path constants, mechanism-specific tests, target/identity files.
- Allowed evidence: `results/research/issue665/`.
- Not allowed: `tools/`, `assets/` binaries, `stage2_RQ-VAE/baseline/`, Stage3 entry, admission/evaluator/archiver, Skill/CLAUDE.md.

## Verification plan

| Unit | Action | Reason |
|---|---|---|
| FFL target equivalence | RUN | new motif target |
| v2 kernel known answers / reference / mutation / grad | RUN | mechanism module changed |
| FFL baseline tests | RUN | copied tree + new target |
| 4-rank DDP smoke | RUN | new candidate |
| real-entry 1-epoch smoke | RUN | mandatory admission |
| Stage2/Stage3 | RUN | issue requires new SID and recall |
| Stage4/R2 | RUN | issue requires archive |

## Infra baseline (checkpoint 1)

Recorded by `results/research/issue665/infra_snapshot_1.json` (sha256 of each public component and asset manifest).

## Execution

### Target and tests
- FFL calibration reused from `#600`; target built with `build_target.py`.
- `zero_curve_all_equal=true`; target sha256 `26d5e714…`.
- 54 tests pass; 5 v2 mutations detected; grad_check PASS; 4-rank DDP PASS.

### Stage2
- `stage2_bb8019d722534795a83d061eb6f2ca0f`, 1000 epochs, 4 ranks, 49 s.
- Collision `0.0746825`; SID sha256 `a9ff36aa…`.
- Layer metrics recorded at `results/stage2_RQ-VAE/TIGER_2018_graphffl_overlapdamp_v2_rq/stage2_metrics/a9ff36aa….json`.

### Stage3
- First generation `Dec-05-2026_20-53-14`: 2,141 hits, but stale frozen trainer `a0780…`, no trace shards; rejected for archive.
- Official generation `Dec-05-2026_21-09-24`: 2,253 / 24,772 (`R@10 0.0909494591`), 4 trace shards, `rank_mismatches=0`.
- Stage4 `audit_20261205T101920Z`: PASS, archive_ready, issues=[].
- R2: `r2:genrec/357/`.
- Verdict: FFL baseline 2,304; delta **−51**; v2 not universal (m4 +98, m3 −167, FFL −51).
