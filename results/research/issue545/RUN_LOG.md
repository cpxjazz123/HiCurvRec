# Issue #545 run log — CurvDiffEmbedRQ

## Issue
`gh issue view 545`; body sha256 `b0e16d42115d836be7cd66521017a9de6e2b990f0ca8ead9f098d85b0f73881c`
(`results/research/issue545_body.txt`).

## Mode
`FROZEN`: the issue authorizes one candidate mechanism (`curvdiff.py`, its tests, the target
builder and reports), not public infrastructure. Public entry points (`tools/`,
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`) are read-only.

## Copy source
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` @ `beefa8f85`; candidate
`stage2_RQ-VAE/TIGER_2018_graphm3_curvdiff_rq`.

Note on §1.0a: the tree named as the copy source by the issue is a frozen historical mechanism
tree; the existing top-level candidates are immutable run sources referenced by earlier R2
archives and their `_runs/<run_id>/<src>` snapshots. Moving them would break those bindings and
concurrent issue evidence without changing this mechanism, so only the issue-named source is
read and one new candidate tree is created.

## Acceptance checklist (verbatim conditions from the issue)
| id | condition |
|---|---|
| C1 | copy provenance: baseline Git SHA, per-file hashes, diff list, frozen input SHAs (train `813b24be…`, undirected `21307d05…`, item_ids `d425d664…`, metadata `7b6ccc7f…`) |
| C2 | `model/__init__.py`, `model/layers.py`, `model/model.py`, `model/utils.py`, `graphcoord.py`, `graphm3.py` byte-identical to #488; new `curvdiff.py`; `train_rqvae.py` binds `motif_tri_curvdiff_coords.npz` |
| C3 | `tests/test_curvdiff.py` plus all baseline tests pass: zero-curvature degeneration; C¹/identity/symmetry/triangle/extreme-value stability; scale invariance and anti-cheat; synthetic tree (negative) and sphere (positive) sign probes; same-degree topology control; nonzero gradients in `alpha` and `Y`; zero-weight equivalence |
| C4 | deterministic real-G build: final `c*`, Euclidean SVD32 vs fixed-c=0 refinement vs adaptive `c*` held-out log/relative distortion and local/global Spearman, target SHA256, coverage exactly `79.1373%` |
| C5 | mutation tests and four-rank gloo `scripts/ddp_smoke.py` pass |
| C6 | Stage2 four-GPU DDP, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans 42; SID SHA, `export_check differing_items == 0`, three-level collision/occupancy/max bucket, quant_error, P/N/C, l1_hard_er, audit_loss, audit_swap_delta, head_max_rank_diff == 0, `c*` and held-out distortion audit |
| C7 | existing SID admission gate; refusal stops the run |
| C8 | Stage3 four-GPU T5, 150 epochs, seed 42, beam 20, same-run beam trace; `predictions/`, `decode_trace.npz` (`rank_mismatches=0`), `decode_trace_table.csv`, `meta.json`, `stage3_analysis.json` |
| C9 | Stage4 audit `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive + ledger |
| C10 | `VERDICT.md`/`RUN_LOG.md`: R@10, paired vs graphm3 `0.099629`/2,468, #538 2,383, #542 2,312, base_rq 2,093, R2 163 2,550, R2 123 2,566; L1/L2/L3/4th first failures, conditional `L2|L1`/`L3|L2`, zero-hit share, `er`; graphm3 reference strictly from `stage3_analysis.json::reference_summary.graphm3` (L1 12,271 / L2 8,104 / L3 1,161 / 4th 768 / 0.3517 / 0.7360) |
| C11 | branch decision: if zero implementation defects and hits > 2,468, keep the identical algorithm/hyperparameters and migrate to `graphwedge` (2,451), `graphm4` (2,306), `graphffl` (2,304), recording learned `c*` per motif |

## Status
- [x] issue read, mode fixed, checklist frozen
- [ ] diagnosis + hypotheses + contract
- [ ] implementation + tests + real-target geometry gate
- [ ] Stage2
- [ ] Stage3
- [ ] Stage4 + R2
- [ ] report + close

## Diagnosis and contract
- `DIAGNOSIS.md` (RC1 Euclidean 32-d truncation vs RC2 quantizer vs RC3 Stage3 transfer; six
  pre-training answers), `HYPOTHESES.json` inherited from #542 (H1 refuted; H2/H3/H4 new).
- `CONTRACT.md` freezes the mechanism; amendment 2026-12-03 aligns the gate with the issue's
  literal comparison (SVD32 c≡0) and records the c=0 stress refinement as a diagnostic.
- Möbius cross term corrected (x²/y² coefficients) before any target build; first-draft code was
  wrong and is covered by mutation A.

## Geometry build (frozen inputs, one deterministic build)
- `results/research/issue545/motif_tri_curvdiff_coords.npz`
  sha256 `d9d4183b12f0a5fec5f12310175e51e33b58591ad30db25e9dd192be126b3337`;
  valid 7,852 / 9,922 = 0.7913727071155009 (identical mask to #488).
- 131,061 pairs (65,536 local upper-`G`, 65,525 global), 20% held out; 3,000 Adam steps at
  lr 1e-2, seed 42, float64, GPU.
- Learned `c* = [+0.32431, +0.34134, +0.32505, +0.32069]`, `max|c*| = 0.34134 > 0.02`.
- Held-out (26,212 pairs), raw tangent frame:
  | candidate | log distortion | rel. error mean | rel. median | Spearman | local / global |
  |---|---:|---:|---:|---:|---|
  | SVD32 (`c≡0`, target A) | 0.177669 | 1.231523 | 0.720609 | 0.498780 | 0.537394 / 0.500562 |
  | c=0 stress refinement (diagnostic) | 0.004711 | 0.071948 | 0.054191 | 0.980007 | 0.970617 / 0.986655 |
  | adaptive `c*` | 0.006206 | 0.083616 | 0.056820 | 0.972619 | 0.962221 / 0.979909 |
- Final standardized frame (what the RQ-VAE reads):
  SVD32 0.177669 / 1.231523 / 0.720609 / 0.498780;
  c=0 0.005446 / 0.078055 / 0.060316 / 0.977766;
  adaptive 0.061311 / 0.937392 / 0.124334 / 0.926566 (local 0.904747, global 0.948968).
- Gate (issue text): `curvature_nonzero`, `raw_log_below_svd`, `raw_rel_below_svd`,
  `std_log_below_svd`, `std_rel_below_svd` all **true** (PASS). Diagnostic:
  the c=0 refinement beats the adaptive target on all four metrics (mean and median, both
  frames); the adaptive target's only advantage over it is the nonzero curvature itself —
  recorded, not hidden.

## Verification
- `pytest tests` -> 51 passed (`tests_r5.log`); mutation suite -> 6 passed (`mutation_r1.log`).
- Four-rank gloo smoke: `DDP_OK world=4 loss=1.63077152 coord=0.00829349` (`ddp_smoke.log`).
- `PROVENANCE.json`: baseline commit `1165c4ed228d826da81ecc8342480479afaafecd`; added
  `curvdiff.py`, `curvdiff_reference.py`, the two test files; only `train_rqvae.py` changed.
- Infra snapshot `infra_start.json` (242 protected files, no missing).
- Trainer binds the target by sha256 (`GraphTarget` load/digest PASS).

## Gate decision
The issue's offline gate passes. Stage2 may be dispatched. The c=0 diagnostic shows the
curvature is not responsible for the gain over SVD32; this is carried into `VERDICT.md`.

## Stage2
- run `stage2_289b7bbad1dd46cdb70844d82d65f6bc`, exit 0, four ranks, 1000 epochs, global batch 4096.
- collision `0.069341`, L1/L2/L3 unique `240/256/256`, max buckets `236/385/113`.
- `audit_loss 0.053142`, `audit_swap_delta 6.358e-05`, head `75493d3c`, checkpoint `2724fe61`.
- SID sha `54d306482a2f8438d39eb827abbe9b1736f4d059a569a9fb6e225e48b8c89e6a`;
  layered record copied to `results/stage2_RQ-VAE/TIGER_2018_graphm3_curvdiff_rq/stage2_metrics/`.
- `l1_hard_er 12.29044`, positive hit rates `0.086186/0.031850/0.016914`, occupancy `240/256/256`.
- encoding changes vs R2 163: `0.97158 / 0.99990 / 1.0`.

## Stage3
- dispatch pid 3632437; variant `TIGER_2018_graphm3_curvdiff_rq`; collision gate `0.0694 < 0.40`;
  quant_error `0.0624`, effective rank `5.70`; frozen protocol 150/NO_EVAL/SKIP_TEST/seed42/beam20.

## Stage3 (single formal run)
- generation `Dec-03-2026_16-02-25`; four ranks, 150 epochs, seed 42, beam 20.
- `test_R@10 = 0.09119166801227192` (2,259 hits), `test_R@5 = 0.07403520103342484`,
  `test_ndcg@10 = 0.06849976853206388`; `test_final.json` sha `53383edc…`; `decode_trace.npz`
  sha `f8a3544e…`; trace `rank_mismatches=0`.
- Paired: base_rq +166, graphm3 −209, #542 −53, gyrocurv2 −121, graphwedge −192, graphm4 −47,
  graphffl −45, R2 163 −291, R2 123 −307.
- First failures L1/L2/L3/4th = 12,979 / 7,888 / 862 / 784; L2|L1 0.33113, L3|L2 0.77926,
  full|L3 0.25764; `er = 12.29044`.
- `stage3_analysis.json` written.

## Stage4 / R2
- Stage4 `audit_20261203T051134Z.json`: **FAIL**, `archive_ready=false`, only
  `stage2_target_identity`: expected the #488 identity from `graphcoord.py`, actual the #545
  curvdiff identity. Public Infra cannot represent a second target module.
- R2 upload not attempted to completion: `upload_stage3.py::check_stage2_target` calls the same
  resolver and refuses. Recorded in `INFRA_FAULTS.md`; issue remains OPEN / INFRA_BLOCKED.

## Packaging resolution (owner-directed BUILD)
- Stage4 first failed only `stage2_target_identity` (new target module unsupported).
- Added optional `target_identity.json` sidecar support in `tools/stage4/target_identity.py`
  (legacy `graphcoord.py` fallback unchanged) and the candidate sidecar; 14 Stage4 tests pass.
- Re-audit `audit_20261203T051726Z.json`: PASS, `archive_ready=true`, `issues=[]`.
- R2 `r2:genrec/241/`, 51 files, exit 0; ledger 256.
- All C1–C10 PASS; C11 not applicable (2,259 ≤ 2,468). Issue closed COMPLETED (negative result).
