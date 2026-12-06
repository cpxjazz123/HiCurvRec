# Issue #715 verdict — SignedGeodesicRecipRQ v2

Mode: **FROZEN**. Source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq`
at `7db15627a9668e677cd4ef71f888eee66b6f0a10`. Candidate:
`stage2_RQ-VAE/TIGER_2018_graphrecip_signedgeo_v2_rq`.

| item | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 provenance | source SHA + per-file SHA | candidate/source hashes frozen | `PROVENANCE.json` | PASS |
| C2 non-zero init | `c_init=-0.1`, `c_max=0.5` | `theta0=atanh(-0.2)`, c=-0.1 | `model/geodesic.py`, `test_trainer_wiring.py` | PASS |
| C2 squared loss | Huber on `d_c^2` | `Huber(d_c^2)`; `c=0` control bitwise baseline | `MODULE_CHECKS.json`, `tests/test_geodesic_v2.py` | PASS |
| C3 identities | `d_c^2(0)` Euclidean; `∂d_c^2/∂c != 0` at 0; exp/log; continuity; clamp | all tested | `tests/test_geodesic_v2.py` | PASS |
| C4 learnability | `c_grad != 0` at -0.1; c moves both ways; 5+ mutants | 7 mutants; 4-rank DDP moved c | `MUTATIONS.md`, `logs/ddp_smoke_v2.log` | PASS |
| C5 DDP | real `world_size=4` smoke | `DDP_OK world=4` | `logs/ddp_smoke_v2.log` | PASS |
| C6 Stage2 | 1000 epochs, four ranks, seed 42 | run `stage2_845268a…`, exit 0, 1000/1000 | `completion_receipt.json` | PASS |
| C6 activation | every-epoch `c_grad`; negative branch called | 0/500 zero-grad epochs; 888 negative calls; c crosses at 575 | `activation_summary.json`, metrics JSONL | PASS |
| C6 SID metrics | `l1_hard_er`, entropy, collision, occupancy | 7.167609 / 6.4831,11.4029,13.1432 / 0.0546261 / 196,231,256 | `stage2_metrics/53c919c9….json` | PASS |
| C7 Stage3 | 150 epochs, seed 42, beam 20, same-run trace | 150/150, trace present | `test_final.json`, `decode_trace.npz` | PASS |
| C7 target | `>= S(recip)=2162` | **2,115 hits / R@10 0.0853787** | `stage3_analysis.json` | **NEGATIVE (valid)** |
| C7 Stage4 | PASS, archive_ready, issues=[] | PASS, true, [] | `audit_20261206T005028Z.json` | PASS |
| C7 R2 | six pieces | `r2:genrec/375/`, 50 files | `r2_ledger.json` key `375` | PASS |
| C8 report | baseline/S/base_rq/R2 paired diffs, row swaps, activation | reported | `REPORT.md`, `stage3_analysis.json` | PASS |

## Interpretation

The implementation defect is fixed: `c` moves from **-0.1 to +0.0864860**, the
hyperbolic branch is called 888 times over 74 epochs, and `c_grad` is non-zero
on **all 500** active epochs. This is the first run that actually exercises
signed curvature for the reciprocal target.

The scientific result is below the gate: **2,115 vs 2,162 (−47)**, and also
−17 vs the frozen recip baseline 2,132. It is +22 over `base_rq` 2,093, but
−435/−451 vs R2 163/123. Per issue #715 §7 this is the "c learns normally but
<2,162" branch: record a negative result, do not tune, rerun, add seeds, or
ablate, and continue with the next reciprocal expert mechanism.

## Hypotheses

- H1 (signed curvature exceeds 2,162): **REFUTED** by the valid 2,115 run.
- H0 (recip remains below the gate): **SUPPORTED** by the valid 2,115 run.
- H2 (#710 detached c): **RESOLVED**; non-detached squared distance fixes it.
- H3 (nonzero c_grad and hyperbolic activation): **SUPPORTED** by 500/500
  non-zero active gradients and 888 negative calls.
- H4 (single-run optimum is positive c after crossing): **INCONCLUSIVE** as a
  general claim; recorded as an observation only.

## Close checklist

1. Production code implemented? **Yes** — real candidate, not a stub.
2. Required tests executed? **Yes** — 52 passed, 7 mutants, DDP smoke.
3. Required training completed? **Yes** — Stage2 1000/1000, Stage3 150/150.
4. Infra boundary respected? **Yes** — `infra_snapshot_start/end` compare
   `ok=true`, no added/removed/changed protected files.
5. Any executable task left? **No** — the issue's negative-result branch is
   reached; no tuning/rerun is authorized.

Result: **COMPLETED (negative scientific result)**. No implementation or
protocol FAIL remains.
